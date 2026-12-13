/* How fast a mapped file's pages come in from the disk, by how they are asked for.

   A model laid out in a file is mapped, and a piece that is held is brought into memory. When the file is in the
   system's cache that is only making the pages the program's; after a restart it is reading the disk, and how
   the reading is asked for decides how fast the disk is used.

     cc -O2 -o map_cold reference/map_cold.c -lpthread
     ./map_cold FILE touch|advise|read THREADS [evict]

   touch:  a byte of every page, the file cut into THREADS pieces, a thread each
   advise: the system is told the whole range will be needed, then touch
   read:   each thread reads its piece of the file in blocks of 8 MiB into a buffer it throws away, then touch
   evict:  first ask the system to drop the file's pages (what a restart does), where it takes such a word

   Says how long the file took to come in and how fast that is. POSIX only: it is a probe. */
#include <fcntl.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
typedef struct { const char *base; int fd; size_t from, to; int read; long seen; } piece_t;
static void *take(void *given) {
    piece_t *p = given;
    if (p->read) {
        const size_t block = 8u << 20;
        char *scratch = malloc(block);
        for (size_t at = p->from; at < p->to; at += block) if (pread(p->fd, scratch, at + block < p->to ? block : p->to - at, (off_t)at) < 0) break;
        free(scratch);
    }
    long seen = 0;
    for (size_t at = p->from; at < p->to; at += 4096) seen += p->base[at];
    p->seen = seen;
    return 0;
}
int main(int argc, char **argv) {
    if (argc < 4) { fprintf(stderr, "map_cold FILE touch|advise|read THREADS [evict]\n"); return 2; }
    const int threads = atoi(argv[3]), fd = open(argv[1], O_RDONLY);
    struct stat seen;
    if (fd < 0 || fstat(fd, &seen)) { perror(argv[1]); return 1; }
    const size_t size = (size_t)seen.st_size;
    char *base = mmap(0, size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (base == MAP_FAILED) { perror("mmap"); return 1; }
    if (argc > 4) {
        const double began = now();
        const int said = msync(base, size, MS_INVALIDATE);
#ifdef __APPLE__
        (void)said;
#else
        posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
#endif
        printf("asked to drop its pages (%d) in %.2f s\n", said, now() - began);
    }
    const double began = now();
    if (!strcmp(argv[2], "advise")) madvise(base, size, MADV_WILLNEED);
    pthread_t ids[64];
    piece_t pieces[64];
    for (int i = 0; i < threads; i++) {
        pieces[i] = (piece_t){base, fd, size / threads * i, i + 1 == threads ? size : size / threads * (i + 1), !strcmp(argv[2], "read"), 0};
        pthread_create(&ids[i], 0, take, &pieces[i]);
    }
    long total = 0;
    for (int i = 0; i < threads; i++) { pthread_join(ids[i], 0); total += pieces[i].seen; }
    const double took = now() - began;
    printf("%s, %d threads: %.2f GiB in %.2f s, %.2f GiB/s (%ld)\n", argv[2], threads, size / 1073741824.0, took, size / 1073741824.0 / took, total);
    return 0;
}
