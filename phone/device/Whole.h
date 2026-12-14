// What a device written in another language calls of the whole-number engine's processor core
// (src/fjotur/engines/whole/forward.c). The model and what a job remembers are the core's own:
// here they are only passed along.
#include <stddef.h>
#include <stdint.h>

// The arithmetic's number: it goes up whenever the same model's file comes to give other whole numbers.
int64_t arithmetic(void);

// A model's file, laid out beforehand (image.py): opened, asked, closed.
void *image_open(const char *path, int threads_one, int threads, char *why, size_t why_room);
const void *image_model(const void *image);
const char *image_holds(const void *image);
int64_t image_bytes(const void *image, int64_t piece);
int image_tied(const void *image);
void image_close(void *image);

int64_t model_vocab(const void *model);
int64_t model_positions(const void *model);
int64_t model_layers(const void *model);
int64_t model_width(const void *model);
int64_t model_kv_heads(const void *model);
int64_t model_head(const void *model);
// (those two are the first layer's.) Whether every layer has as many heads to remember, of the same width.
int model_layers_alike(const void *model);
// Whether the model bends its scores towards a limit before it gives them out, and scores as it gives them out
// where they lie (of a model that does not bend them: as they are). A pass gives the scores before bending, and
// the best token by them.
int model_bends(const void *model);
void bent(const void *model, int32_t *scores, int64_t count);

// What one job remembers of so many layers.
void *state_of(const void *model, int64_t layers, int64_t room);
void state_free(void *state);
int64_t state_read(const void *state);
int64_t state_room(const void *state);
void state_stands_at(void *state, int64_t read);
int16_t *state_keys(void *state, const void *model, int64_t at);
int16_t *state_values(void *state, const void *model, int64_t at);
// Forget everything past the first keep tokens: 0, or -1 having forgotten nothing where the model keeps matrices and only some are to go.
int64_t rewind_to(void *state, int64_t keep);

// One pass of a job through layers first up to last: 0, or -1 having changed nothing.
int64_t read_part(const void *model, void *state, int64_t first, int64_t last, const int64_t *tokens, const int32_t *hidden, int64_t count, int64_t from,
                  int32_t *scores, int64_t *best, int64_t *seen, int32_t *out);
