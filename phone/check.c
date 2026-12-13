/* What a device without Python runs to show it computes the model as every other device does, and how fast.

   A model laid out beforehand (``image.py``) is opened, a fixed text of 300 tokens is read, and 48 tokens are
   written after it one at a time. Three hashes say what was computed: the scores after the text, the tokens
   written, and the scores after each of them. They are the ones ``whole_check`` on any other device gives for
   the same model, to the letter; the times are this device's. Nothing here is the engine: it calls it. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* the engine (forward.c) */
void *image_open(const char *path, int threads_one, int threads, char *why, size_t why_room);
const void *image_model(const void *image);
void image_close(void *image);
void *state_new(const void *model, int64_t room);
void state_free(void *state);
int64_t model_vocab(const void *model);
int64_t read_tokens(const void *model, void *state, const int64_t *tokens, int64_t count, int64_t from, int32_t *scores, int64_t *best, int64_t *seen);
int64_t step(const void *model, void *state, int64_t token, int32_t *scores, int64_t *seen);
int64_t rewind_to(void *state, int64_t keep);

/* -- SHA-256, as FIPS 180-4 has it ---------------------------------------------------------------------- */
typedef struct { uint32_t h[8]; uint64_t bytes; uint8_t block[64]; size_t held; } sha_t;
static const uint32_t SHA_K[64] = {
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3,
    0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13,
    0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208,
    0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};
static uint32_t turned(uint32_t x, int by) { return (x >> by) | (x << (32 - by)); }
static void sha_block(sha_t *s, const uint8_t *p) {
    uint32_t w[64], v[8];
    for (int i = 0; i < 16; i++) w[i] = (uint32_t)p[4 * i] << 24 | (uint32_t)p[4 * i + 1] << 16 | (uint32_t)p[4 * i + 2] << 8 | p[4 * i + 3];
    for (int i = 16; i < 64; i++) {
        const uint32_t a = turned(w[i - 15], 7) ^ turned(w[i - 15], 18) ^ (w[i - 15] >> 3), b = turned(w[i - 2], 17) ^ turned(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + a + w[i - 7] + b;
    }
    memcpy(v, s->h, sizeof(v));
    for (int i = 0; i < 64; i++) {
        const uint32_t one = v[7] + (turned(v[4], 6) ^ turned(v[4], 11) ^ turned(v[4], 25)) + ((v[4] & v[5]) ^ (~v[4] & v[6])) + SHA_K[i] + w[i];
        const uint32_t two = (turned(v[0], 2) ^ turned(v[0], 13) ^ turned(v[0], 22)) + ((v[0] & v[1]) ^ (v[0] & v[2]) ^ (v[1] & v[2]));
        v[7] = v[6]; v[6] = v[5]; v[5] = v[4]; v[4] = v[3] + one; v[3] = v[2]; v[2] = v[1]; v[1] = v[0]; v[0] = one + two;
    }
    for (int i = 0; i < 8; i++) s->h[i] += v[i];
}
static void sha_start(sha_t *s) {
    static const uint32_t first[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
    memcpy(s->h, first, sizeof(first)); s->bytes = 0; s->held = 0;
}
static void sha_more(sha_t *s, const void *given, size_t count) {
    const uint8_t *p = given;
    s->bytes += count;
    while (count) {
        const size_t take = 64 - s->held < count ? 64 - s->held : count;
        memcpy(s->block + s->held, p, take); s->held += take; p += take; count -= take;
        if (s->held == 64) { sha_block(s, s->block); s->held = 0; }
    }
}
/* The first 12 letters of the hash in hexadecimal: what the other devices' reports show. */
static void sha_said(sha_t *s, char said[13]) {
    const uint64_t bits = s->bytes * 8;
    uint8_t end[72] = {0x80};
    const size_t pad = (s->held < 56 ? 56 : 120) - s->held;
    for (int i = 0; i < 8; i++) end[pad + i] = (uint8_t)(bits >> (56 - 8 * i));
    sha_more(s, end, pad + 8);
    snprintf(said, 13, "%08x%04x", s->h[0], s->h[1] >> 16);
}

/* -- the check ------------------------------------------------------------------------------------------ */
#define READ 300
#define WRITTEN 48
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static int by_time(const void *a, const void *b) { const double x = *(const double *)a, y = *(const double *)b; return (x > y) - (x < y); }

/* Scores go out as the engine hands them to whoever asks: 32-bit floating point, the whole number over 2^12. */
static void scores_into(sha_t *s, const int32_t *scores, int64_t vocab, float *as_given) {
    for (int64_t i = 0; i < vocab; i++) as_given[i] = (float)scores[i] / 4096.0f;
    sha_more(s, as_given, (size_t)vocab * sizeof(float));
}

/* Read the text and write after it, once for each count of threads given; the report goes into ``out``. Gives
   0, or -1 with the reason in ``out``. */
int64_t whole_check(const char *path, const int *threads, int counts, char *out, size_t room) {
    size_t at = 0;
    char why[200] = "";
    #define SAY(...) do { if (at < room) at += (size_t)snprintf(out + at, room - at, __VA_ARGS__); } while (0)
    for (int c = 0; c < counts; c++) {
        void *image = image_open(path, threads[c], threads[c], why, sizeof(why));
        if (!image) { at = 0; SAY("the model could not be opened: %s\n", why); return -1; }
        const void *m = image_model(image);
        const int64_t vocab = model_vocab(m), most = vocab < 150000 ? vocab : 150000;
        void *state = state_new(m, READ + WRITTEN + 8);
        int32_t *scores = malloc(sizeof(int32_t) * (size_t)vocab);
        float *as_given = malloc(sizeof(float) * (size_t)vocab);
        int64_t text[READ], written[WRITTEN], best = -1;
        double took[WRITTEN];
        for (int64_t n = 0; n < READ; n++) text[n] = (7919 * n + 13) % most;
        sha_t after, theirs, tokens;
        char said[3][13];
        for (int round = 0; round < 2; round++) {  /* the first time through is also what gets everything read from the file */
            rewind_to(state, 0);
            const double began = now();
            if (read_tokens(m, state, text, READ, READ - 1, scores, &best, 0)) { at = 0; SAY("the text could not be read\n"); return -1; }
            const double read = now() - began;
            sha_start(&after); scores_into(&after, scores, vocab, as_given);
            sha_start(&theirs); sha_start(&tokens);
            int64_t token = best;
            for (int n = 0; n < WRITTEN; n++) {
                const double start = now();
                const int64_t next = step(m, state, token, scores, 0);
                took[n] = now() - start;
                if (next < 0) { at = 0; SAY("a token could not be written\n"); return -1; }
                written[n] = token; token = next;
                scores_into(&theirs, scores, vocab, as_given);
            }
            sha_more(&tokens, written, sizeof(written));
            if (round == 0) continue;
            sha_said(&after, said[0]); sha_said(&tokens, said[1]); sha_said(&theirs, said[2]);
            qsort(took, WRITTEN, sizeof(double), by_time);
            if (c == 0) SAY("scores after %d: %s\n%d written: %s their scores: %s\n", READ, said[0], WRITTEN, said[1], said[2]);
            else SAY("  (the same: %s %s %s)\n", said[0], said[1], said[2]);
            SAY("%d thread(s): read %d in %.0f ms; %d written one at a time: %.2f %.2f %.2f ms a token\n", threads[c], READ, read * 1000, WRITTEN,
                took[0] * 1000, took[WRITTEN / 2] * 1000, took[WRITTEN - 1] * 1000);
        }
        free(scores); free(as_given); state_free(state); image_close(image);
    }
    return 0;
}

#ifdef CHECK_MAIN
/* check FILE [threads ...] */
int main(int argc, char **argv) {
    int threads[16], counts = 0;
    char out[4096];
    for (int i = 2; i < argc && counts < 16; i++) threads[counts++] = atoi(argv[i]);
    if (!counts) threads[counts++] = 1;
    if (argc < 2) { fprintf(stderr, "check FILE [threads ...]\n"); return 2; }
    const int64_t failed = whole_check(argv[1], threads, counts, out, sizeof(out));
    fputs(out, stdout);
    return failed ? 1 : 0;
}
#endif
