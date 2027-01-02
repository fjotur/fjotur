/* The whole-number model of integer_spec.py in whole numbers: one token at a time, or many at once.

   Every step is the one ``Reference`` in integer_spec.py takes, written with 32- and 64-bit integers. Nothing
   is kept in floating point. The model's sums take 8-bit values ("values.run"): they are narrowed here, after
   mixing them a block of columns at a time if the model says that too ("values.mix"), and summed two rows
   against two positions at a time where the processor can. Products of several positions are done in the
   processor's matrix unit where it has one. What a layer remembers about a job is the keys and values of every
   position it has read (16-bit).

   What a processor has to have of its own here is the sums of 8-bit by 8-bit products (``ways``), which are
   exact however they are added up. Everything that rounds is written once below, for every processor.

   A right shift of a negative number is taken to round down (it does on every compiler this was built with;
   the check against the reference would show one where it does not). */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#if defined(__ARM_NEON) && defined(__aarch64__)
#include <arm_neon.h>
#define NEON 1    /* 64-bit Arm's vector instructions: every 64-bit Arm processor has them, not every one the sums below */
#endif
#if defined(NEON) && defined(__ARM_FEATURE_DOTPROD)
#define DOT8 1
#if defined(__ARM_FEATURE_MATMUL_INT8)
#define PAIRS 1   /* two rows of 8-bit numbers against two others, eight columns of each, in one instruction */
#endif
#endif
#if defined(__ARM_FEATURE_SME)
#include <arm_sme.h>
#define UNIT8 1  /* the processor's matrix unit: sums of 8-bit by 8-bit products, 16 rows against 16 positions, 4 columns an instruction */
#endif
#if defined(__x86_64__) && defined(__AVX2__)
#include <immintrin.h>
#define EIGHTS 1  /* 32 bytes an instruction: sums of 8-bit by 8-bit products, 8 rows of 4 columns at a time */
#endif
#include <time.h>
#include <pthread.h>
#include <stdatomic.h>
#ifdef __APPLE__
#include <dispatch/dispatch.h>
#endif

#define TOP 32767
#define STREAM 8388607
#define SCORE 10
#define LOGIT 12

typedef struct way way_t;
/* A matrix kept in runs of small whole numbers, a few bits a weight. Along a row the columns go in runs; some
   runs together are a super-block. A weight is

       D * sc * q - Dm * m

   q its small number, sc and m its run's scale and offset, D and Dm its super-block's: whole numbers all, the
   row's grid as any row's. Every run's |D * sc| * (the most a small number of the kind is) + |Dm * m| is within
   2^23 - 1 (whoever writes a model sees to it), so a weight multiplied out is too. The kinds are ``runs_kinds``. */
typedef struct {
    int32_t kind;                              /* by its number in ``runs_kinds`` */
    const uint8_t *small;                      /* outs x (the bytes of a row): the small numbers, packed as the kind says, a super-block after another */
    const int8_t *scale;                       /* outs x runs: sc; 0 in a kind whose runs have none (1 then) */
    const uint8_t *less;                       /* outs x runs: m; 0 in a kind without offsets */
    const int32_t *block_scale, *block_less;   /* outs x super-blocks: D, and Dm (0 in a kind without offsets) */
} runs_t;
typedef struct {
    const int8_t *w;       /* outs x cols, a row after another; or 0 where only ``laid`` is kept (the way it is laid for, or the
                              one below it, then does it however few the positions), or where the weights are in ``runs`` */
    const int32_t *by;     /* outs: the shift after each row's sum (may be negative) */
    const int64_t *bias;   /* outs, or 0 */
    int64_t outs, cols;
    const int8_t *pair;    /* the same weights with rows 2r and 2r + 1 laid eight columns of one, then eight of the other, or 0 */
    const way_t *many;     /* how its sums are done in a call of model_t.from positions or more (see ``ways``); 0: the way few are done.
                              Two products that take the same values in one hand-out are given the same one. */
    const void *laid;      /* the same weights laid out the way ``many`` wants them */
    const runs_t *runs;    /* the weights kept in runs of small whole numbers, in place of ``w``; else 0. Such a product is done by this
                              program's own sums, or in a call of many positions by a way that takes such weights (``many``, and nothing
                              laid), against values in runs of 32 columns that are not mixed (whoever loads a model sees to all of it) */
} product_t;

/* A layer's feed-forward step as a mixture of experts: a router scores every expert for a position, the
   position goes through the best-scoring ``chosen`` (of equal scores, the lower-numbered), each a gate, an up
   and a down of its own on the layer's grids, and what they make is added up by what each counts for. */
typedef struct {
    product_t route;            /* count x width: every expert's score for a position, a whole number of 2^-fine once cut off at TOP */
    const product_t *experts;   /* three to an expert: gate, up, down; a down's sums come FINER bits finer than the stream */
    int64_t count, chosen;      /* experts, and how many a position goes through */
    int32_t fine;
    int32_t mixing;             /* how the chosen experts are weighted: see ``mixings`` */
    const product_t *shared;    /* if given: a gate, an up and a down that every position goes through as well, on grids of their own */
    product_t share;            /* one row: the score that expert is counted by, a whole number of 2^-SHARE once cut off at TOP */
    const int16_t *shared_curve;  /* its curve (2 * TOP + 1), and the shift of curve * up */
    int32_t by_shared_inner;
    const int32_t *sigmoid;     /* 2 * TOP + 1: what a score of 2^-SHARE counts for, of 2^16 */
    int32_t joined;             /* the shift after the chosen experts' sums are added up: onto the stream's grid, or FINER bits finer where
                                   what a step makes goes back to several streams */
    int64_t most;               /* what an expert makes is cut off at this either way: the stream's limit as finely as its sums are kept, or so
                                   many bits past it where it goes back to several streams by a share of it */
} mixture_t;
#define FINER 6                 /* an expert's sums are kept this many bits finer than the stream until they are added up */

/* A layer's feed-forward step as a dense step and, beside it, a mixture of experts, each normalised before the
   two are added (the file's "feed" 1). The dense step is the layer's gate, up and down, whose sums come on a grid
   of what that half makes. The router and the experts read the stream themselves, over its root and the small
   number there, each through gains of its own. What the router reads is kept to ASKED bits and summed against
   its rows as it is, in 64 bits: nothing of it is mixed, narrowed to 8 bits or cut into runs, so the stream's
   small columns still count beside its large ones. A position goes through the ``chosen`` best-scoring experts
   (of equal scores, the lower-numbered), each counted for the softmax of the chosen ones' own scores; an expert
   is a gate, an up and a down on the experts' own grids and curve, its inner values on a grid of the position's
   own. What each half made is cut off at WRITTEN, brought over its root and multiplied by its gains as the
   division leaves it, rounded once onto the grid of what the step makes; the two are added there. */
typedef struct {
    const int32_t *gain_asked, *each_asked;     /* width: the router's gains, and for each column the shift after them */
    const int32_t *gain_read, *each_read;       /* width: the same of what an expert reads (16 bits) */
    int64_t floor_asked[2], floor_read[2];      /* what stands under each root beside the row's squares, and its root rounded up */
    const int8_t *route;                        /* count x width: the router's rows, one after another */
    const int32_t *by_route;                    /* count: the shift after each row's sum; the scores are then whole numbers of 2^-fine once cut off at TOP */
    const product_t *experts;                   /* three to an expert: gate, up, down; a down's sums come as they are */
    const int32_t *down_by;                     /* count x width: the shift after each row's sum of an expert's down, before the position's own halvings are
                                                   taken off it: onto the grid of what the experts make, FINER bits finer */
    const int16_t *curve;                       /* 2 * TOP + 1: the experts' own */
    int64_t count, chosen;                      /* experts, and how many a position goes through */
    int32_t fine, joined;                       /* the scores' grid; the shift after the chosen experts' sums are added up */
    int64_t most;                               /* what an expert makes is cut off at this either way, as finely as its sums are kept */
    const int32_t *gain_dense, *each_dense, *gain_made, *each_made;  /* width each: of what the dense step made and of what the experts made, its gains
                                                                        and for each column what is added to the row's own shift once it took them */
    int64_t floor_dense[2], floor_made[2];
} beside_t;
#define ASKED_MOST 33554431     /* what a router beside a dense step reads is cut off at this either way: 2^(ASKED - 1) - 1, of ASKED 26 bits */
/* The arithmetic's number, as shifts.py has it (ARITHMETIC): it goes up whenever the same model's file comes to
   give other whole numbers. A device says it with which model it computes. */
#define ARITHMETIC 2
int64_t arithmetic(void) { return ARITHMETIC; }

/* A layer that keeps a matrix (MATRIX) has no keys to look back over: each head of values keeps a matrix (a key's
   width by a value's) that every position changes and then reads, in order. Besides the layer's own ``q``, ``k``,
   ``v`` (what a position's query, key and value are summed to, 16 bits each) and ``o``: */
typedef struct {
    product_t z, write, fade;       /* the gate's sums; how much is written (2^-11 once cut off at TOP, read by ``model_t.sigmoid``); what a head's fading is
                                       made of (2^-10 once cut off at TOP; its bias is each head's own number) */
    const int8_t *taps;             /* (the queries', the keys' and the values' columns) x model_t.taps: what each column is summed by with the same column
                                       of the positions before it, the earliest position first, its own last */
    const int32_t *by_taps;         /* as many columns: the shift after that sum */
    int32_t to_table[3];            /* the query's, the key's and the value's sums, to the grid the sigmoid's table is read by */
    int32_t by_value;               /* the value past its curve, onto the 24-bit grid it is kept on */
    int32_t finer_read;             /* how many bits finer a value's grid is than the grid of what is read */
    const int32_t *rate;            /* value heads: what each head adds to the logarithm its fading is read by */
    const int32_t *gain;            /* a value's width: what is read takes these once brought to length one */
    int64_t floor[2];               /* what stands under the root beside the squares of what is read, and its root rounded up */
    int32_t gate_to_table, by_given;  /* the gate, to the table's grid; and the shift after what was read takes its gain and the gate past its curve */
    int32_t gate_alone;             /* 1: the gate is summed on the table's grid and goes through the sigmoid alone, whose 16 bits multiply what was
                                       read; 0: through the curve (the gate times its sigmoid) */
} matrix_t;

typedef struct {
    product_t q, k, v, o, gate, up, down;       /* gate, up, down: of a layer that is not a mixture (else nothing) */
    const int32_t *gain_attn, *gain_mlp;        /* width */
    int32_t bare_attn, by_attn, bare_mlp, by_mlp;  /* the grid before the gain, and the shift after it */
    int32_t by_scores, by_mixed, by_inner;      /* shifts of the attention scores, of the mixed values, of curve * up */
    int32_t stream_in, stream_mid;              /* shifts of the stream before each addition */
    const int16_t *curve;                       /* 2 * TOP + 1 */
    int32_t fine;                               /* this layer keeps its attention scores to 2^-fine */
    const mixture_t *mixture;                   /* its feed-forward step as a mixture of experts; 0: one gate, up and down */
    int32_t kind;                               /* what mixes its positions: ATTENTION, or one of the kinds below */
    /* Attention with a gate (GATED): a head's query and key are brought to length one and multiplied by gains
       (a head's width of them, the same for every head) before they are turned, and what attention gives is
       multiplied, number by number, by the sigmoid of a gate summed beside the query. */
    product_t let;                              /* the gate's sums: whole numbers of 2^-11 once cut off at TOP, read by ``model_t.sigmoid`` */
    const int32_t *gain_q, *gain_k;             /* head */
    int32_t by_gain_q, by_gain_k;               /* the shifts after those gains */
    int32_t by_let;                             /* the shift after the gate multiplies what attention gave */
    const matrix_t *matrix;                     /* of a layer that keeps a matrix (MATRIX); else 0 */
    /* Attention that looks only at positions chosen for it (``model_t.budget``; else nothing): what a position's few
       small queries and its one small key are summed to; the gains each takes once brought to length one (a small
       width of them), and the shifts after; and the shift after a query's sum with a group's key. */
    product_t choose_q, choose_k;               /* (small queries x small width) x width; small width x width */
    const int32_t *gain_cq, *gain_ck;
    int32_t by_gain_cq, by_gain_ck, by_choose;
    /* A layer that looks back, by its own sizes (the same in every layer of most models): heads of queries, heads of
       keys and values, a head's width; how many of a head's columns are turned by the position (the first ones), and
       the table they are turned by (positions x half as many, each). */
    int64_t heads, kv_heads, head, turned;
    const int16_t *cos, *sin;
    int64_t window;                             /* how many positions it looks at, itself among them (0: every one before it) */
    int64_t v_from_k;                           /* whether a value is taken from the key's sum (it has no product of its own) */
    /* What the stream's two readings in the layer have besides, in a file that says so (``reading``): a shift after
       the gain for each column, where the gains have a scale each (0: ``by_attn``, ``by_mlp`` for all); and what
       stands under the root beside the row's squares, with its root rounded up (0, 0: nothing). */
    const int32_t *each_attn, *each_mlp;
    int64_t floor_attn[2], floor_mlp[2];
    /* Where what goes into the feed-forward step's last product is on a grid of each position's own (0 where the
       layer has one grid for it, ``by_inner``): the shift after each row's sum of that product, before the
       position's own halvings are taken off it. The product's own shifts are then nothing: its sums come as they
       are, and are rounded once, here. */
    const int32_t *down_by;
    /* Of a layer of normalised attention (``NORMED``; its gains are ``gain_q``, ``gain_k``, and ``by_gain_q``,
       ``by_gain_k`` what is added to a row's own shift once it took them): what stands under the root of a head's
       query, key and value, with its root rounded up; and what is added to a value's own shift (it takes no gain). */
    int64_t floor_q[2], floor_k[2], floor_v[2];
    int64_t by_value;
    /* Where what each step makes is normalised before it is added to the stream (0: it is added as it is): its
       gains, for each column what is added to the row's own shift once it took them, and what stands under the
       root. The step's last product then sums onto a grid of what it makes, not the stream's. */
    const int32_t *gain_back_attn, *gain_back_mlp, *each_back_attn, *each_back_mlp;
    int64_t floor_back_attn[2], floor_back_mlp[2];
    const beside_t *beside;                     /* its feed-forward step as a dense step beside a mixture of experts (``mixture`` is then nothing); else 0 */
} layer_t;
#define ATTENTION 0
#define GATED 1
#define MATRIX 2
#define NORMED 3   /* attention whose queries, keys and values are each brought to length one, a head at a time, and rounded once */
#define NORMED_LET 4  /* ... whose queries and keys are, a value being its sum as it comes, and what it gives going through a gate */
/* What a layer has by its kind, which the steps ask for by what it is and not by the number: whether what attention
   gives goes through a gate summed beside the query (``let``, ``by_let``), and whether a head's value is brought to
   length one. */
static inline int lets(const layer_t *y) { return y->kind == GATED || y->kind == NORMED_LET; }
static inline int values_over_root(const layer_t *y) { return y->kind == NORMED; }
#define WRITTEN 2147483647  /* what a step makes is cut off at this either way, where it is normalised before it joins the stream */

/* A model that keeps several streams to a position mixes them into what a step reads, at each place (two to a
   layer, one before the scores), where a model of one stream normalises it: each stream is brought to length one
   and takes its own gains; all of them go through a narrow product, its sums through the curve (the number times
   its sigmoid), and a wide product whose sums the sigmoid's table turns into a weight for every number of every
   stream; the weighted streams added up are what the step reads. A third product of the same normalised streams
   says, through the table, how much of what the step makes goes back to each stream. */
typedef struct {
    product_t down, up, back;   /* low x (streams x width); (streams x width) x low; streams x (streams x width), or nothing at the last place */
    const int32_t *gain;        /* streams x width */
    int32_t bare, by;           /* the grid before the gain, and the shift after it */
    int32_t to_table;           /* the narrow product's sums, to the grid the sigmoid's table is read by */
    int32_t read;               /* the shift after the weighted streams are added up */
    int64_t floor[2];           /* what stands under the root of each stream's normalisation beside its squares, and its root rounded up; 0: nothing */
} mixing_t;

/* What a model adds to its several streams, before one of its layers, from a table read by its tokens. The rows a
   position reads are found and read outside this code (which rows is whole-number arithmetic on the tokens, the
   same for every core): a pass is given them, a position's end to end. Here: two products of them, a key for
   every stream and a value for all; each stream and its key brought to length one with gains; the sum of their
   products, times a fixed number for the root of the width, whose root with the sign the sigmoid's table turns
   into that stream's share of the value; and that brought to length one again, each number summed with the same
   number of positions before it (so many, so far apart), through the curve. Both are added to the stream. */
typedef struct {
    int64_t layer;              /* the layer it is read before */
    int64_t wide;               /* how many numbers a position reads */
    int64_t taps, apart;        /* positions a number is summed over (its own last), and how far apart they lie */
    product_t key, value;       /* (streams x width) x wide; width x wide */
    const int32_t *gain_key, *gain_asked, *gain_again;  /* streams x width each */
    int32_t bare[3], by[3];     /* for the keys, the streams they are asked with, and what was added: the grid before the gain, the shift after */
    int64_t root;               /* the root of the width's reciprocal, of 2^15 */
    int32_t told, added;        /* the shifts after a stream's sum of products takes that root, and after the table's 16 bits take the value */
    const int8_t *taps_w;       /* (streams x width) x taps: the earliest position first */
    const int32_t *by_taps;     /* streams x width: the shift after each column's sum over positions */
    int32_t to_table;           /* that sum, to the grid the sigmoid's table is read by */
    int32_t to_stream[2];       /* what is added, and the curved sums, onto the stream's grid */
    int64_t floor[3][2];        /* under the root of each of the three normalisations (the keys, the streams, what was added), as ``mixing_t.floor`` */
} table_t;

typedef struct {
    int64_t layers, width, vocab, positions;
    const layer_t *layer;
    const int8_t *embed;        /* vocab x width */
    const int32_t *embed_in;    /* vocab: the shift that puts a token's row on the stream's grid */
    product_t scores;           /* vocab x width: the weights the scores are summed with (the token table, unless the values are mixed) */
    const int32_t *gain_last; int32_t bare_last, by_last;
    const int32_t *exp;         /* 2561 */
    int threads;                /* as many threads as this take a step over several positions */
    int threads_one;            /* and as many as this a product over one position, which waits for the weights to be read more than for a thread */
    int64_t least;                 /* a product of fewer weights than this is not handed out to threads */
    void *pool;                 /* threads of our own that work is handed out to (pool_new); 0: the system hands it out, where it can */
    int64_t from;                  /* a call of this many positions or more does each product the way the product names (product_t.many) */
    int64_t block;                 /* a product over many positions takes this many at a time against all its rows; 0: all of them */
    int64_t run;                   /* the sums take 8-bit values, scaled per run of this many columns ("values.run"); never 0: whoever loads a model sees to it */
    int64_t mix;                   /* they are mixed in blocks of this many columns before they are narrowed ("values.mix"); 0: not */
    const int8_t *signs;        /* the sign each column takes before the mixing */
    int dot8;                   /* the way few are done: sum 8-bit numbers against 8-bit numbers sixteen at a time, where the processor can */
    int pairs;                  /* and sum two rows against two positions at a time, where the processor can */
    double *spent;              /* if given: seconds added up by kind of step, thirteen numbers (q o, k v, gate up, down, scores, attention, the whole call,
                                   the chosen experts where each has a thread, the products that mix several streams, the heads of the layers
                                   that keep a matrix, choosing which positions are looked at, and of that choosing finding the best groups
                                   and the scoring: the last two are the seconds of all the threads together, the others the clock's) */
    int64_t *done;                 /* if given: products counted by the way they were done (in the order of ``ways``) */
    const way_t *below;         /* if given: in a call of fewer positions than ``from``, though of ``from_below`` or more, a product marked for
                                   a way goes this one instead. It takes the weights as that way has them laid, which whoever loads sees to. */
    int64_t from_below;
    const int32_t *sigmoid;     /* 2 * TOP + 1, or 0: what a gate of 2^-11 lets through, of 2^16 (a model with layers that have a gate) */
    /* A model with layers that keep a matrix (else nothing): heads of keys, heads of values (several to a head of
       keys), a key's width and a value's; how many positions a column is summed over (itself the last); in which
       order the heads of values are given to such a layer's last product (``head_at``); and the two tables a
       head's fading is read by. */
    int64_t key_heads, value_heads, key_wide, wide, taps, heads_out;
    const int32_t *soft;        /* 2 * TOP + 1: the logarithm of the softplus of what a head's fading is made of (2^-10), to 2^-11 */
    const int32_t *keep;        /* FASTEST - SLOWEST + 1: by the logarithm of the rate (2^-11, from SLOWEST), how much of a matrix is kept, of 2^31 */
    const runs_t *embed_runs;   /* the token table kept in runs of small whole numbers, in place of ``embed``; else 0 */
    int64_t streams;            /* how many streams a position keeps beside one another, each of ``width`` numbers (0 or 1: one, as most models) */
    const mixing_t *mixing;     /* of a model with several: 2 * layers + 1, how they are mixed at each place */
    int32_t back;               /* ... and the shift after what a step makes is multiplied by what goes back to a stream (of 2^15) */
    const table_t *table;       /* what such a model reads from a table by its tokens; 0: nothing */
    /* A model whose attention looks only at positions chosen for it (else 0): at how many (a whole number of groups),
       in groups of how many positions one after another; and how many small queries a position chooses by, how wide
       (at least as wide as what a head has turned: so many of their columns are turned, the first ones). See ``choosing``. */
    int64_t budget, group, small_queries, small_wide;
    /* The stream's limit either way (2^23 - 1 in most models; 2^31 - 1 where a file keeps it to 32 bits: its rows
       are then past 24 bits where they are normalised, ``wide_rows``); whether a row over its root is multiplied by
       its gains as the division leaves it and rounded once (else it is put on a grid of its own first); and what
       the reading before the scores has besides (as a layer's: ``layer_t``). */
    int64_t most;
    int32_t wide_rows, as_left;
    const int32_t *each_last;
    int64_t floor_last[2];
    /* Of a model that bends its scores towards a limit before it gives them out: the table they are bent by
       (``cap_count`` numbers: what a score of each size is bent to; one past it, to the last), else 0. Nothing
       here reads it: the scores a pass gives and the best token are those before bending, and whoever gives the
       model's scores out, or draws a token from them, bends them first (``bent``). */
    const int32_t *cap;
    int64_t cap_count;
} model_t;

/* What a position's stream takes: its streams side by side. */
static inline int64_t stream_width(const model_t *m) { return (m->streams > 1 ? m->streams : 1) * m->width; }

/* A layer's heads' widths together: what a position's queries, and what attention gives it, take there (the model's
   width in most models); and what a position's keys take, and as much its values: what a job remembers of it. */
static inline int64_t heads_width(const layer_t *y) { return y->heads * y->head; }
static inline int64_t kept_width(const layer_t *y) { return y->kv_heads * y->head; }
/* In a layer that keeps a matrix: what a position's queries (or keys) take, what its values take, and the three together. */
static inline int64_t keys_width(const model_t *m) { return m->key_heads * m->key_wide; }
static inline int64_t values_width(const model_t *m) { return m->value_heads * m->wide; }
/* Which head of values a layer that keeps a matrix gives at each place to its last product, by the number the
   model's file says: 0, the heads as they are (a key's heads of values together); 1, a key apart (place r * Kh + g
   takes head g * R + r, of Kh heads of keys and R heads of values to each): the order a matrix's columns lie in
   where they could not be put in the model's own. */
static inline int64_t head_at(const model_t *m, int64_t place) {
    return m->heads_out ? place % m->key_heads * (m->value_heads / m->key_heads) + place / m->key_heads : place;
}
static inline int64_t entering_width(const model_t *m) { return 2 * keys_width(m) + values_width(m); }

/* What a pass works in: asked of ``grab`` and handed back with ``drop`` (see "memory a pass works in", where
   they are written: they need each system's own calls). */
static void *grab(size_t bytes);
static void drop(void *at);

/* Room that a way of doing products keeps between one product and the next, so that it is not asked for and
   given back every time: it grows to the most that has been asked of it. */
typedef struct { void *at[2]; size_t size[2]; } room_t;
static void *room_for(room_t *r, int which, size_t bytes) {
    if (r->size[which] < bytes) { drop(r->at[which]); r->at[which] = grab(bytes); r->size[which] = bytes; }
    return r->at[which];
}
static void room_free(room_t *r) { drop(r->at[0]); drop(r->at[1]); }

/* What a product is given: ``n`` positions' values, narrowed. */
typedef struct {
    int64_t n;                   /* n positions, each of cols values */
    const int8_t *high, *low;    /* high holds them narrowed; low what else the way asked for (``needs``) */
    const int32_t *steps;        /* what each run of each position was divided by */
    int64_t *out; int64_t step;     /* position j's sums start at out + j * step */
    int64_t *out2; int64_t step2;   /* the same for the second product, if there is one */
    room_t *room;
} given_t;

/* One way of doing the sums of ``n`` positions' values against the rows of a product, or of two products that
   take the same values. Every way gives the same whole numbers; which one a product goes is settled when the
   model is loaded, by whoever loads it. */
#define PAIRED 1   /* needs: the narrowed values also in pairs of positions (in ``low``) */
struct way {
    const char *name;
    int (*takes)(int64_t run);                 /* can it be used here, for a model whose values are in runs of this many columns? */
    int (*needs)(const model_t *);          /* what it wants prepared of each position's values besides the narrowing; or 0: nothing */
    void (*sums)(const model_t *, const product_t *, const product_t *, const given_t *);
    int sooner;                             /* it takes weights whose runs' scales go into their small numbers (``runs_kind_t.folds``) from half as many positions */
};

/* The largest whole number a run's values can have been divided by: a 16-bit value over 127, rounded up, is at
   most 259, and a mixed value is at most the block's size times a 16-bit one. */
static inline int64_t step_most(const model_t *m) { return 259 * (m->mix > 0 ? m->mix : 1); }

/* What a job keeps of a pass so that the last positions it read there can be given back one by one (``stand_at``):
   a matrix, what the last positions left for the next, and a group's keys added up stand only as they are, so they
   are kept as they stood before the first of those positions, with what each of them brought. Going back is then
   putting them as they stood and bringing the positions that stay to them again, which is a small part of reading
   those positions (none of what a position brings depends on a position after it); giving all of them back is
   the putting alone. */
typedef struct back {
    int64_t wanted;             /* asked of the job's next pass: keep this of its last so many positions (the pass takes the asking with it) */
    int64_t rows;               /* positions there is room to keep it of (asked of more, a pass keeps nothing) */
    int64_t from, count;        /* what is kept: of ``count`` positions (0: of none), the first of them read after ``from`` positions */
    int64_t stands;             /* how many positions the job's matrices and the like stand at, as they are now */
    /* of the part of the model the pass went through, what bringing positions again takes: said here, since the
       model's own record of a layer is gone once the layer is let go of, and the job may be put back after that */
    int64_t keeping, looking;   /* how many of its layers keep a matrix, and how many look back */
    int64_t table_rows;         /* positions the table's sums reach back over (0: the part has no layer a table is read before) */
    int64_t *chooses;           /* for each layer that looks back: whether it chooses the positions it looks at */
    /* as they stood before the first of those positions, laid out as the job's own: */
    int32_t *matrix; int64_t *share, *coarser; int16_t *tail, *table_tail; int64_t *filling;
    /* what each of those positions brought, a position after another: */
    int16_t *unit_q, *unit_k;   /* ... x the layers that keep a matrix x the keys' widths together: each head's query and key, of length one */
    int32_t *value, *written;   /* ... x those layers x the values; ... x those layers x value heads */
    int64_t *keeps;             /* ... x those layers x value heads */
    int16_t *entering;          /* ... x those layers x (queries, keys, values): what the position's were summed to */
    int16_t *again;             /* ... x the stream's width: what the table's step added, brought to length one */
    int64_t *small;             /* ... x the layers that look back x small width: the position's small key, as it joins its group's sum */
} back_t;

/* What a job remembers. A layer that looks back keeps its positions' keys and values: every position's, or, where
   it looks at its last positions only and the memory was made for that, the last so many, written round a ring (a
   position in the row its own number leaves when divided by the rows there are; ``oldest``: the earliest it still
   has). A layer that keeps a matrix keeps that, however long the text: so it gives back positions it has read only
   by what ``back`` keeps of the pass that read them (``rewind_to``, ``stand_at``). The
   layers of each sort lie one after another, in the order of the part of the model the memory is for. */
typedef struct {
    int64_t read, room;            /* positions read, positions there is room for */
    int16_t *keys, *values;     /* the layers that look back, one after another: rows x kv_heads x head of each (``start``, ``rows``) */
    int32_t *matrix;            /* the layers that keep a matrix (none: 0) x value heads x a value's width x a key's width: a head's matrix lies a
                                   value's column after another, so that what it gives for a key or a query is a row of plain sums */
    int64_t *share, *coarser;   /* ... x value heads: how much of a head's matrix counts (of 2^31), and how many times it has been halved */
    int16_t *tail;              /* ... x (taps - 1) x (queries, keys, values): what the last positions' were summed to, the earliest first */
    int16_t *table_tail;        /* a part with the layer a table is read before: (taps - 1) x apart positions x the stream's width, what the last
                                   positions added from it, brought to length one, the earliest first (else 0) */
    /* A model whose attention looks only at positions chosen for it (else 0), for the layers that look back: */
    int16_t *chose;             /* ... x (room / group) x small width: the key of every group of positions read whole */
    int64_t *filling;           /* ... x small width: the small keys of the group not yet read whole, added up */
    back_t *back;               /* what is kept to give back positions of the last pass by (0: nothing is) */
    /* For each layer that looks back, in the part's order: */
    const int64_t *start;       /* how many numbers into ``keys`` its own begin (its values likewise) */
    const int64_t *rows;        /* how many positions it has rows for: ``room``, or fewer where it keeps its last ones only */
    int64_t *oldest;            /* the earliest position whose keys and values its rows still hold (0 until a row is written over) */
} state_t;
static inline int16_t *keys_of(const state_t *s, int64_t slot) { return s->keys + s->start[slot]; }
static inline int16_t *values_of(const state_t *s, int64_t slot) { return s->values + s->start[slot]; }

static inline double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
#define TIMED(slot, what) do { double began_ = m->spent ? now() : 0; what; if (m->spent) m->spent[slot] += now() - began_; } while (0)
/* Seconds added to a slot by several threads at once: the seconds of all of them together, not of the clock. */
static pthread_mutex_t spent_by_several = PTHREAD_MUTEX_INITIALIZER;
static void spent_more(const model_t *m, int slot, double seconds) {
    pthread_mutex_lock(&spent_by_several);
    m->spent[slot] += seconds;
    pthread_mutex_unlock(&spent_by_several);
}

/* What rounds, written once: ``shift``, ``clamp``, ``summed``, and what a row's normalising, attention's weights
   and a run's narrowing go by. The card's kernels are given the same text. */
typedef int64_t whole;
#define ROUNDS static inline
#include "rounding.h"

/* -- threads of our own ------------------------------------------------------------------------------
   Work is handed out many times for one token (a hundred and some), a few tens of microseconds each. Threads
   that stay up between two hand-outs take the next one at once: each keeps looking for ``spin`` seconds after
   the last work it saw and only then goes to sleep, to be woken by the next hand-out that needs it.

   A hand-out is one number, ``state``: which hand-out it is, how many parts it has, and how many are taken. A
   thread takes a part by moving that number on by one, so a thread that looked at an earlier hand-out cannot
   take a part of a later one. What to call is written before the number and is not changed while a part is
   still out. */
typedef void (*share_fn)(void *, int64_t part, int64_t parts);
typedef struct pool pool_t;
typedef struct { pool_t *pool; int index; } seat_t;
struct pool {
    int workers; pthread_t *threads; seat_t *seats;
    pthread_mutex_t lock, one;   /* lock: going to sleep and waking; one: one hand-out at a time */
    pthread_cond_t wake;
    _Atomic uint64_t state; /* hand-out << 32 | parts << 16 | parts taken */
    _Atomic(share_fn) fn; _Atomic(void *) ctx;
    _Atomic int64_t left;           /* parts not finished */
    _Atomic uint64_t asleep;  /* one bit per worker */
    _Atomic int stop;
    double spin;
};
#define PARTS_OF(s) ((int64_t)(((s) >> 16) & 0xffff))
#define TAKEN_OF(s) ((int64_t)((s) & 0xffff))

static inline void relax(void) {
#if defined(__aarch64__)
    __asm__ volatile("yield");
#elif defined(__x86_64__)
    __asm__ volatile("pause");
#endif
}

static void take(pool_t *p) {
    for (;;) {
        uint64_t s = atomic_load(&p->state);
        if (TAKEN_OF(s) >= PARTS_OF(s)) return;
        share_fn fn = atomic_load(&p->fn);
        void *ctx = atomic_load(&p->ctx);
        if (!atomic_compare_exchange_weak(&p->state, &s, s + 1)) continue;  /* taken: this hand-out was not over, so fn and ctx are its own */
        fn(ctx, TAKEN_OF(s), PARTS_OF(s));
        atomic_fetch_sub(&p->left, 1);
    }
}

/* Worker ``index`` is wanted by a hand-out of more than index + 1 parts (the thread handing out takes part too). */
static inline int wanted(uint64_t s, uint64_t seen, int index) { return (s >> 32) != seen && index < PARTS_OF(s) - 1; }

static void *work(void *given) {
    seat_t *seat = given;
    pool_t *p = seat->pool;
    const int index = seat->index;
    const uint64_t bit = (uint64_t)1 << index;
    uint64_t seen = 0, s;
#ifdef __APPLE__
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);
#endif
    for (;;) {
        double until = 0;
        for (int64_t spins = 1;; spins++) {
            if (atomic_load(&p->stop)) return 0;
            s = atomic_load(&p->state);
            if (wanted(s, seen, index)) break;
            if (spins & 63) { relax(); continue; }
            const double t = now();
            if (until == 0) until = t + p->spin;
            if (t < until) continue;
            pthread_mutex_lock(&p->lock);
            atomic_fetch_or(&p->asleep, bit);
            while (!atomic_load(&p->stop) && !wanted(atomic_load(&p->state), seen, index)) pthread_cond_wait(&p->wake, &p->lock);
            atomic_fetch_and(&p->asleep, ~bit);
            pthread_mutex_unlock(&p->lock);
            until = 0;
        }
        seen = s >> 32;
        take(p);
    }
}

/* ``threads`` counts the thread that hands out, so threads - 1 are started. They look for work for ``spin_us``
   microseconds after the last before sleeping. */
void *pool_new(int threads, int64_t spin_us) {
    if (threads > 63) threads = 63;
    if (threads < 2) return 0;
    pool_t *p = calloc(1, sizeof(pool_t));
    p->workers = threads - 1; p->spin = spin_us * 1e-6;
    p->threads = calloc((size_t)p->workers, sizeof(pthread_t)); p->seats = calloc((size_t)p->workers, sizeof(seat_t));
    pthread_mutex_init(&p->lock, 0); pthread_mutex_init(&p->one, 0); pthread_cond_init(&p->wake, 0);
    for (int i = 0; i < p->workers; i++) {
        p->seats[i].pool = p; p->seats[i].index = i;
        pthread_create(&p->threads[i], 0, work, &p->seats[i]);
    }
    return p;
}

void pool_free(void *given) {
    pool_t *p = given;
    if (!p) return;
    atomic_store(&p->stop, 1);
    pthread_mutex_lock(&p->lock); pthread_cond_broadcast(&p->wake); pthread_mutex_unlock(&p->lock);
    for (int i = 0; i < p->workers; i++) pthread_join(p->threads[i], 0);
    free(p->threads); free(p->seats); free(p);
}

static void pool_run(pool_t *p, int64_t parts, share_fn fn, void *ctx) {
    pthread_mutex_lock(&p->one);
    atomic_store(&p->fn, fn); atomic_store(&p->ctx, ctx); atomic_store(&p->left, parts);
    const uint64_t s = (((atomic_load(&p->state) >> 32) + 1) << 32) | ((uint64_t)parts << 16);
    atomic_store(&p->state, s);
    if (atomic_load(&p->asleep) & (((uint64_t)1 << (parts - 1)) - 1)) {  /* someone this hand-out wants is asleep */
        pthread_mutex_lock(&p->lock); pthread_cond_broadcast(&p->wake); pthread_mutex_unlock(&p->lock);
    }
    take(p);
    while (atomic_load(&p->left) > 0) relax();
    pthread_mutex_unlock(&p->one);
}

/* ``parts`` calls of fn(ctx, part, parts), on as many threads as there are parts where that can be done. */
static void hand_out(const model_t *m, int64_t parts, share_fn fn, void *ctx) {
    if (parts < 2) { fn(ctx, 0, 1); return; }
    pool_t *p = m->pool;
    if (p) {
        if (parts > p->workers + 1) parts = p->workers + 1;
        pool_run(p, parts, fn, ctx);
        return;
    }
#ifdef __APPLE__
    dispatch_apply((size_t)parts, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t t) { fn(ctx, (int64_t)t, parts); });
#else
    for (int64_t t = 0; t < parts; t++) fn(ctx, t, parts);
#endif
}

/* -- sums over rows of weights, for one position or many, spread over threads ------------------- */

/* Threads do not all go at one speed: one may be on a slower core, or sharing its core with something else, or
   (in the matrix unit, which belongs to a group of cores) sharing its unit. Work dealt out in equal shares
   beforehand waits for the slowest. So a step's rows or positions are a pile: each thread takes a few at a time
   until none are left, and a slow thread simply ends up having taken fewer. */
#define TAKING(all, parts) ((all) / (8 * (parts)) > 0 ? (all) / (8 * (parts)) : 1)

typedef struct {
    const product_t *p, *p2;     /* p2: a second product of the same values, done in the same hand-out */
    int64_t n;                   /* n positions, each of cols values */
    const int8_t *high, *low;    /* high holds the values, low holds them in pairs of positions (or 0) */
    int64_t *out, *out2;         /* position j's sums start at out + j * step */
    int64_t step, step2, block;
    const int32_t *steps; int64_t run; int dot8, pairs;  /* steps: what each run of each position was divided by */
    int64_t step_most;                                   /* and the largest that can be */
    const int32_t *offs;         /* for weights in runs with offsets: each run's step times the sum of its narrowed values (as ``steps``) */
} sums_t;

/* -- the sums: the values are 8-bit ("values.run") ------------------------------------------------------
   A position's values come as 8-bit numbers and, for each run of columns, the whole number they were divided
   by. A run's sum of 8-bit against 8-bit is multiplied back by that number and the runs are added up. With
   short runs of unmixed values, a value multiplied back is at most 127 * 259 = 32893 (a little past 16 bits),
   so a 32-bit lane that gathers a quarter of a run's products holds ``flush`` runs of them before it has to go
   to 64 bits. With long runs, or mixed values (whose steps are the block's size times larger), no lane holds
   even one: a run's sum is taken in 32 bits (1024 columns of 127 * 127 at most) and multiplied back in 64. */

/* A position's values with each column's sign, then every block of columns times the matrix of +1 and -1 that
   doubles itself ([[H, H], [H, -H]]): sums and differences only. A mixed value is below ``block`` * 2^15. */
static void mix(const int16_t *x, int64_t cols, int64_t block, const int8_t *signs, int32_t *out) {
    for (int64_t i = 0; i < cols; i++) out[i] = (int32_t)x[i] * signs[i];
    int64_t half = 1;
#ifdef NEON
    if (block >= 4) {  /* the first two doublings, inside each four numbers: (a+b, a-b, c+d, c-d), then (p+r, q+t, p-r, q-t) */
        const uint32x4_t even = vreinterpretq_u32_u64(vdupq_n_u64(0xffffffffu));
        for (int64_t i = 0; i < cols; i += 4) {
            int32x4_t v = vld1q_s32(out + i), other = vrev64q_s32(v);
            v = vbslq_s32(even, vaddq_s32(v, other), vsubq_s32(other, v));
            other = vextq_s32(v, v, 2);
            vst1q_s32(out + i, vcombine_s32(vget_low_s32(vaddq_s32(v, other)), vget_high_s32(vsubq_s32(other, v))));
        }
        for (half = 4; half < block; half *= 2)
            for (int64_t b = 0; b < cols; b += 2 * half) {
                int32_t *low = out + b, *high = low + half;
                for (int64_t i = 0; i < half; i += 4) {
                    const int32x4_t a = vld1q_s32(low + i), c = vld1q_s32(high + i);
                    vst1q_s32(low + i, vaddq_s32(a, c)); vst1q_s32(high + i, vsubq_s32(a, c));
                }
            }
    }
#endif
    for (; half < block; half *= 2)
        for (int64_t b = 0; b < cols; b += 2 * half) {
            int32_t *low = out + b, *high = low + half;
            for (int64_t i = 0; i < half; i++) { const int32_t a = low[i], c = high[i]; low[i] = a + c; high[i] = a - c; }
        }
}

/* The values of one position (whole numbers below 2^24 either way), narrowed: ``plain`` as they are, ``paired``
   (if given) into this position's half of a layout that puts eight columns of one position, then eight of the
   next. */
static void narrow(const int32_t *x, int64_t cols, int64_t run, int8_t *plain, int8_t *paired, int32_t *steps) {
    for (int64_t g = 0, lo = 0; lo < cols; g++, lo += run) {
        const int64_t hi = lo + run < cols ? lo + run : cols;
        int32_t largest = 0;
        int64_t i = lo;
#ifdef NEON
        int32x4_t most = vdupq_n_s32(0);
        for (; i + 4 <= hi; i += 4) most = vmaxq_s32(most, vabsq_s32(vld1q_s32(x + i)));
        largest = vmaxvq_s32(most);
#endif
        for (; i < hi; i++) { const int32_t a = x[i] < 0 ? -x[i] : x[i]; if (a > largest) largest = a; }
        const int32_t by = (int32_t)step_of(largest), twice = 2 * by;
        steps[g] = by;
        /* x / by rounded to the nearest, halves upward, is (2x + by) / (2 by) rounded down. 128 times the divisor is
           added first so that nothing is negative (the divisor is at least 2/127 of the largest value), and taken off
           the result. The division is a multiplication by a floating point reciprocal. The number divided is below
           2^27 and not always held exactly, but the answer is at most 256 and the two roundings move it by less
           than 256 * 2^-22: it lands within one of the answer, and what is left over sets it right. */
        const int32_t lift = 128 * twice + by;
        const float inverse = 1.0f / (float)twice;
        i = lo;
#ifdef NEON
        const int32x4_t lifts = vdupq_n_s32(lift), twices = vdupq_n_s32(twice);
        for (; i + 8 <= hi; i += 8) {  /* the same steps, eight values at a time */
            int32x4_t q[2];
            for (int k = 0; k < 2; k++) {
                const int32x4_t n = vaddq_s32(vshlq_n_s32(vld1q_s32(x + i + 4 * k), 1), lifts);
                int32x4_t got = vcvtq_s32_f32(vmulq_n_f32(vcvtq_f32_s32(n), inverse));
                const int32x4_t left = vmlsq_s32(n, got, twices);
                got = vsubq_s32(got, vreinterpretq_s32_u32(vcgeq_s32(left, twices)));   /* a true comparison is -1 */
                got = vaddq_s32(got, vreinterpretq_s32_u32(vcltzq_s32(left)));
                q[k] = vsubq_s32(got, vdupq_n_s32(128));
            }
            vst1_s8(plain + i, vmovn_s16(vcombine_s16(vmovn_s32(q[0]), vmovn_s32(q[1]))));
        }
#endif
        for (; i < hi; i++) {
            const int32_t n = 2 * x[i] + lift;
            int32_t q = (int32_t)((float)n * inverse);
            const int32_t left = n - q * twice;
            q += (left >= twice) - (left < 0);
            plain[i] = (int8_t)(q - 128);
        }
    }
    if (paired) for (int64_t i = 0; i < cols; i++) paired[2 * (i & ~(int64_t)7) + (i & 7)] = plain[i];
}

/* A row's sum, as the product hands it on. Its limit is set where it is taken up (the stream's sums have none). */
static inline int64_t finish8(const product_t *p, int64_t o, int64_t total) {
    return summed(total, p->bias ? p->bias[o] : 0, p->by[o], no_limit());
}

#ifdef DOT8
static inline __attribute__((always_inline)) int64_t one8(const int8_t *r, const int8_t *v, const int32_t *st, int64_t groups, int64_t run, int64_t flush) {
    int64_t total = 0;
    for (int64_t g = 0; g < groups; ) {
        const int64_t stop = g + flush < groups ? g + flush : groups;
        int32x4_t acc = vdupq_n_s32(0);
        for (; g < stop; g++) {
            const int8_t *a = r + g * run, *b = v + g * run;
            int32x4_t t = vdupq_n_s32(0);
            for (int64_t d = 0; d < run; d += 16) t = vdotq_s32(t, vld1q_s8(a + d), vld1q_s8(b + d));
            acc = vmlaq_s32(acc, t, vld1q_dup_s32(st + g));
        }
        total += vaddlvq_s32(acc);
    }
    return total;
}
/* One row against four positions: the weights are read once for four sums. */
static inline __attribute__((always_inline)) void four8(const int8_t *r, const int8_t *v, int64_t cols, const int32_t *st, int64_t groups, int64_t run, int64_t flush, int64_t *total) {
    total[0] = total[1] = total[2] = total[3] = 0;
    for (int64_t g = 0; g < groups; ) {
        const int64_t stop = g + flush < groups ? g + flush : groups;
        int32x4_t a0 = vdupq_n_s32(0), a1 = a0, a2 = a0, a3 = a0;
        for (; g < stop; g++) {
            const int64_t c = g * run;
            int32x4_t t0 = vdupq_n_s32(0), t1 = t0, t2 = t0, t3 = t0;
            for (int64_t d = c; d < c + run; d += 16) {
                const int8x16_t a = vld1q_s8(r + d);
                t0 = vdotq_s32(t0, vld1q_s8(v + d), a); t1 = vdotq_s32(t1, vld1q_s8(v + cols + d), a);
                t2 = vdotq_s32(t2, vld1q_s8(v + 2 * cols + d), a); t3 = vdotq_s32(t3, vld1q_s8(v + 3 * cols + d), a);
            }
            a0 = vmlaq_s32(a0, t0, vld1q_dup_s32(st + g)); a1 = vmlaq_s32(a1, t1, vld1q_dup_s32(st + groups + g));
            a2 = vmlaq_s32(a2, t2, vld1q_dup_s32(st + 2 * groups + g)); a3 = vmlaq_s32(a3, t3, vld1q_dup_s32(st + 3 * groups + g));
        }
        total[0] += vaddlvq_s32(a0); total[1] += vaddlvq_s32(a1); total[2] += vaddlvq_s32(a2); total[3] += vaddlvq_s32(a3);
    }
}
/* One row against ``count`` positions (up to four), a run at a time: the run's sum in 32 bits, multiplied back
   in 64. For runs too long or steps too large for the lanes above, and for a last run shorter than the rest. */
static inline __attribute__((always_inline)) void wide8(const int8_t *r, const int8_t *v, int64_t cols, int64_t count, const int32_t *st, int64_t groups, int64_t run, int64_t *total) {
    for (int64_t k = 0; k < count; k++) total[k] = 0;
    for (int64_t g = 0, lo = 0; lo < cols; g++, lo += run) {
        const int64_t hi = lo + run < cols ? lo + run : cols;
        int32x4_t t[4];
        for (int64_t k = 0; k < count; k++) t[k] = vdupq_n_s32(0);
        int64_t d = lo;
        for (; d + 16 <= hi; d += 16) {
            const int8x16_t a = vld1q_s8(r + d);
            for (int64_t k = 0; k < count; k++) t[k] = vdotq_s32(t[k], vld1q_s8(v + k * cols + d), a);
        }
        for (int64_t k = 0; k < count; k++) {
            int32_t part = vaddvq_s32(t[k]);
            for (int64_t i = d; i < hi; i++) part += (int32_t)v[k * cols + i] * (int32_t)r[i];
            total[k] += (int64_t)part * st[k * groups + g];
        }
    }
}
/* One row against one position, where a lane cannot hold more than one run's products. Four lane-vectors take the
   products sixteen at a time in turn: with one, every sixteen wait for the sixteen before them, and a row took
   half as long again (timed: 4864 rows of 896 columns, 0.086 ms against 0.055; the plain loop, as this compiler
   makes it, takes the same 0.055). */
static inline __attribute__((always_inline)) int64_t wide8_one(const int8_t *r, const int8_t *v, int64_t cols, const int32_t *st, int64_t run) {
    int64_t total = 0;
    for (int64_t g = 0, lo = 0; lo < cols; g++, lo += run) {
        const int64_t hi = lo + run < cols ? lo + run : cols;
        int32x4_t t0 = vdupq_n_s32(0), t1 = t0, t2 = t0, t3 = t0;
        int64_t d = lo;
        for (; d + 64 <= hi; d += 64) {
            t0 = vdotq_s32(t0, vld1q_s8(v + d), vld1q_s8(r + d));
            t1 = vdotq_s32(t1, vld1q_s8(v + d + 16), vld1q_s8(r + d + 16));
            t2 = vdotq_s32(t2, vld1q_s8(v + d + 32), vld1q_s8(r + d + 32));
            t3 = vdotq_s32(t3, vld1q_s8(v + d + 48), vld1q_s8(r + d + 48));
        }
        for (; d + 16 <= hi; d += 16) t0 = vdotq_s32(t0, vld1q_s8(v + d), vld1q_s8(r + d));
        int32_t part = vaddvq_s32(vaddq_s32(vaddq_s32(t0, t1), vaddq_s32(t2, t3)));
        for (int64_t i = d; i < hi; i++) part += (int32_t)v[i] * (int32_t)r[i];
        total += (int64_t)part * st[g];
    }
    return total;
}
#endif
#ifdef PAIRS
/* Two rows against two positions, both laid out in pairs. A lane is (position, row): (0, 0) (0, 1) (1, 0) (1, 1), and
   gathers a whole run's products of its own, so ``flush`` here is a quarter of the other. */
static inline __attribute__((always_inline)) void pair8(const int8_t *r, const int8_t *v, const int32_t *s0, const int32_t *s1, int64_t groups, int64_t run, int64_t flush, int64_t *total) {
    int64x2_t low = vdupq_n_s64(0), high = low;
    for (int64_t g = 0; g < groups; ) {
        const int64_t stop = g + flush < groups ? g + flush : groups;
        int32x4_t acc = vdupq_n_s32(0);
        for (; g < stop; g++) {
            const int8_t *a = r + 2 * g * run, *b = v + 2 * g * run;
            int32x4_t t = vdupq_n_s32(0);
            for (int64_t d = 0; d < 2 * run; d += 16) t = vmmlaq_s32(t, vld1q_s8(b + d), vld1q_s8(a + d));
            acc = vmlaq_s32(acc, t, vcombine_s32(vld1_dup_s32(s0 + g), vld1_dup_s32(s1 + g)));
        }
        low = vaddw_s32(low, vget_low_s32(acc)); high = vaddw_high_s32(high, acc);
    }
    total[0] = vgetq_lane_s64(low, 0); total[1] = vgetq_lane_s64(low, 1); total[2] = vgetq_lane_s64(high, 0); total[3] = vgetq_lane_s64(high, 1);
}
#endif

static void rows8(const product_t *p, const sums_t *s, int64_t *out, int64_t step, int64_t first, int64_t last) {
    const int64_t cols = p->cols, run = s->run, groups = (cols + run - 1) / run, block = s->block > 0 ? s->block : s->n;
    int fast = 0, pairs = 0, wide = 0;
    int64_t flush = 0;
#ifdef DOT8
    if (run % 16 == 0 && cols % run == 0) flush = (int64_t)2147483647 / (run * (int64_t)127 * (int64_t)127 * s->step_most);  /* runs a lane of a whole run's products holds */
    fast = s->dot8 && flush >= 1;
    wide = s->dot8 && !fast;
#ifdef PAIRS
    pairs = fast && s->pairs && p->pair;
#endif
#endif
#define RUN_OF(call) (run == 32 ? call(32) : call(run))   /* the usual run written out, so the inner loop has no count to look at */
    for (int64_t b = 0; b < s->n; b += block) {
        const int64_t end = b + block < s->n ? b + block : s->n;
        for (int64_t o = first; o < last; ) {
            const int8_t *w = p->w + o * cols;
#ifdef PAIRS
            if (pairs && !(o & 1) && o + 1 < last) {
                const int8_t *r = p->pair + o * cols;
                for (int64_t j = b; j < end; ) {
                    const int32_t *st = s->steps + j * groups;
                    if (!(j & 1) && j + 1 < end) {
                        int64_t t[4];
#define PAIR(n) pair8(r, s->low + j * cols, st, st + groups, groups, n, flush, t)
                        RUN_OF(PAIR);
                        out[j * step + o] = finish8(p, o, t[0]); out[j * step + o + 1] = finish8(p, o + 1, t[1]);
                        out[(j + 1) * step + o] = finish8(p, o, t[2]); out[(j + 1) * step + o + 1] = finish8(p, o + 1, t[3]);
                        j += 2;
                    } else {  /* a position without its partner in this run of positions */
#define ONE(n) one8(w, s->high + j * cols, st, groups, n, 4 * flush)
#define NEXT(n) one8(w + cols, s->high + j * cols, st, groups, n, 4 * flush)
                        out[j * step + o] = finish8(p, o, RUN_OF(ONE)); out[j * step + o + 1] = finish8(p, o + 1, RUN_OF(NEXT));
                        j++;
                    }
                }
                o += 2;
                continue;
            }
#endif
#ifdef DOT8
            if (fast) {
                int64_t j = b;
                for (; j + 4 <= end; j += 4) {
                    int64_t t[4];
#define FOUR(n) four8(w, s->high + j * cols, cols, s->steps + j * groups, groups, n, 4 * flush, t)
                    RUN_OF(FOUR);
                    for (int k = 0; k < 4; k++) out[(j + k) * step + o] = finish8(p, o, t[k]);
                }
#define LAST(n) one8(w, s->high + j * cols, s->steps + j * groups, groups, n, 4 * flush)
                for (; j < end; j++) out[j * step + o] = finish8(p, o, RUN_OF(LAST));
                o++;
                continue;
            }
            if (wide) {
                int64_t j = b;
                int64_t t[4];
                for (; j + 4 <= end; j += 4) {
                    wide8(w, s->high + j * cols, cols, 4, s->steps + j * groups, groups, run, t);
                    for (int k = 0; k < 4; k++) out[(j + k) * step + o] = finish8(p, o, t[k]);
                }
                for (; j < end; j++) out[j * step + o] = finish8(p, o, wide8_one(w, s->high + j * cols, cols, s->steps + j * groups, run));
                o++;
                continue;
            }
#endif
            for (int64_t j = b; j < end; j++) {  /* the plain way: a run's sum fits 32 bits for runs up to 1024 columns */
                const int8_t *v = s->high + j * cols;
                int64_t total = 0;
                for (int64_t g = 0, lo = 0; lo < cols; g++, lo += run) {
                    const int64_t hi = lo + run < cols ? lo + run : cols;
                    int32_t part = 0;
                    for (int64_t i = lo; i < hi; i++) part += (int32_t)v[i] * (int32_t)w[i];
                    total += (int64_t)part * s->steps[j * groups + g];
                }
                out[j * step + o] = finish8(p, o, total);
            }
            o++;
        }
    }
}

/* -- the sums: the weights kept in runs of small whole numbers ----------------------------------------------
   A row's sum against a position's narrowed values (each run of 32 columns with its step) is

       sum over super-blocks of  D * [sum over its runs of sc * (sum over the run of q * n) * step]
                               - Dm * [sum over its runs of m * (step * sum over the run of n)]

   exactly: whole numbers add up the same however they are grouped, so this is the sum of the weights multiplied
   out, which is what the reference takes. A run's sc * (sum of q * n) fits 32 bits in every kind (at most
   128 * 32 * 127 * 32, whatever 8-bit number a run's scale is); times the step it does not in every kind, so that
   product is taken into 64 bits. The second bracket's (step * sum of n) is the same for every row and comes ready
   (``sums_t.offs``); times m and added over a super-block's runs it fits 32 bits (255 * 259 * 127 * 32 * 8 is
   under 2^31, whatever unsigned 8-bit number a run's offset is).

   A kind says how a super-block's small numbers are packed (the bytes are the GGUF format's own for its blocks):
     0  4 bits, 8 runs of 32, 0..15: byte i of the p-th 32 bytes holds number i of run 2p (low half) and of run 2p + 1 (high half)
     1  5 bits, 8 runs of 32, 0..31: 32 bytes first, bit j of byte i the fifth bit of number i of run j; then as kind 0
     2  6 bits, 16 runs of 16, -32..31: 128 bytes of low four bits, then 64 of top pairs of bits; each half of the
        super-block is four stretches of 32 numbers, their low bits the low and high halves of two stretches of 32
        bytes, their top bits the four pairs of bits of one stretch of 32 bytes; a number is its six bits less 32
     3  8 bits, one run of 32 with a scale of its own (a super-block is that run), -128..127: a byte each
     4  3 bits, 16 runs of 16, -4..3: 32 bytes of top bits, then 64 of low pairs of bits; each half of the
        super-block is 32 bytes of low pairs, the pair p of byte i being number i of the half's p-th 32 (two
        runs); that number's top bit is bit p (first half) or 4 + p (second) of top byte i; a number is its
        three bits less 4 */
/* Columns to a run, runs to a super-block, bytes of a super-block's small numbers; and ``folds``: in a kind with
   two runs of 16 to a run of values, a scale a run and no offsets, how far below nothing its small numbers go (4:
   they are -4..3), for a way that multiplies a run's scale into its small numbers where that fits 8 bits (see
   ``runs_laid``); 0 in the other kinds. (The 6-bit kind is built alike, but its scales would have to be within
   -4..3, and the files there are have 8-bit ones.) */
typedef struct { int32_t run, runs, size, folds; } runs_kind_t;
static const runs_kind_t runs_kinds[] = {{32, 8, 128, 0}, {32, 8, 160, 0}, {16, 16, 192, 0}, {32, 1, 32, 0}, {16, 16, 96, 4}};
#define RUNS_KINDS ((int64_t)(sizeof(runs_kinds) / sizeof(runs_kinds[0])))
int64_t runs_known(void) { return RUNS_KINDS; }   /* for whoever loads a model: the kinds this build computes are the first so many */
#define RUNS_OF_VALUES 32                          /* such weights are summed against values narrowed in runs of this many columns */
static inline int64_t columns_a_block(int kind) { return (int64_t)runs_kinds[kind].run * runs_kinds[kind].runs; }

/* A super-block's small numbers, a byte each. */
static void unpack_plain(int kind, const uint8_t *q, int8_t *u) {
    if (kind == 3) { memcpy(u, q, 32); return; }
    if (kind == 2) {
        for (int half = 0; half < 2; half++) {
            const uint8_t *low = q + 64 * half, *top = q + 128 + 32 * half;
            int8_t *to = u + 128 * half;
            for (int i = 0; i < 32; i++) {
                to[i] = (int8_t)(((low[i] & 15) | ((top[i] & 3) << 4)) - 32);
                to[32 + i] = (int8_t)(((low[32 + i] & 15) | (((top[i] >> 2) & 3) << 4)) - 32);
                to[64 + i] = (int8_t)(((low[i] >> 4) | (((top[i] >> 4) & 3) << 4)) - 32);
                to[96 + i] = (int8_t)(((low[32 + i] >> 4) | (((top[i] >> 6) & 3) << 4)) - 32);
            }
        }
        return;
    }
    if (kind == 4) {
        for (int half = 0; half < 2; half++) {
            const uint8_t *low = q + 32 + 32 * half;
            for (int pair = 0; pair < 4; pair++)
                for (int i = 0; i < 32; i++)
                    u[128 * half + 32 * pair + i] = (int8_t)((((low[i] >> (2 * pair)) & 3) | (((q[i] >> (4 * half + pair)) & 1) << 2)) - 4);
        }
        return;
    }
    const uint8_t *fifth = kind == 1 ? q : 0, *halves = kind == 1 ? q + 32 : q;
    for (int p = 0; p < 4; p++)
        for (int i = 0; i < 32; i++) {
            const uint8_t both = halves[32 * p + i];
            u[64 * p + i] = (int8_t)((both & 15) + (fifth ? ((fifth[i] >> (2 * p)) & 1) << 4 : 0));
            u[64 * p + 32 + i] = (int8_t)((both >> 4) + (fifth ? ((fifth[i] >> (2 * p + 1)) & 1) << 4 : 0));
        }
}
#ifdef DOT8
static inline __attribute__((always_inline)) void unpack(const int kind, const uint8_t *q, int8_t *u) {
    const uint8x16_t low4 = vdupq_n_u8(15);
    if (kind == 3) { vst1q_u8((uint8_t *)u, vld1q_u8(q)); vst1q_u8((uint8_t *)u + 16, vld1q_u8(q + 16)); return; }
    if (kind == 2) {
        const uint8x16_t top2 = vdupq_n_u8(48);  /* where a number has its pair of top bits */
        const int8x16_t less = vdupq_n_s8(32);
        for (int half = 0; half < 2; half++) {
            const uint8_t *low = q + 64 * half, *top = q + 128 + 32 * half;
            int8_t *to = u + 128 * half;
            for (int i = 0; i < 32; i += 16) {
                const uint8x16_t a = vld1q_u8(low + i), b = vld1q_u8(low + 32 + i), t = vld1q_u8(top + i);
                vst1q_s8(to + i, vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(a, low4), vandq_u8(vshlq_n_u8(t, 4), top2))), less));
                vst1q_s8(to + 32 + i, vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(b, low4), vandq_u8(vshlq_n_u8(t, 2), top2))), less));
                vst1q_s8(to + 64 + i, vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(a, 4), vandq_u8(t, top2))), less));
                vst1q_s8(to + 96 + i, vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(b, 4), vandq_u8(vshrq_n_u8(t, 2), top2))), less));
            }
        }
        return;
    }
    if (kind == 4) {
        const uint8x16_t low2 = vdupq_n_u8(3), four = vdupq_n_u8(4);
        for (int half = 0; half < 2; half++)
            for (int i = 0; i < 32; i += 16) {
                const uint8x16_t pairs = vld1q_u8(q + 32 + 32 * half + i), top = vld1q_u8(q + i);
                for (int pair = 0; pair < 4; pair++) {
                    const uint8x16_t two = vandq_u8(vshlq_u8(pairs, vdupq_n_s8((int8_t)(-2 * pair))), low2);
                    const uint8x16_t third = vandq_u8(vtstq_u8(top, vdupq_n_u8((uint8_t)(1 << (4 * half + pair)))), four);
                    vst1q_s8(u + 128 * half + 32 * pair + i, vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(two, third)), vreinterpretq_s8_u8(four)));
                }
            }
        return;
    }
    if (kind == 0) {
        for (int p = 0; p < 4; p++)
            for (int i = 0; i < 32; i += 16) {
                const uint8x16_t both = vld1q_u8(q + 32 * p + i);
                vst1q_u8((uint8_t *)u + 64 * p + i, vandq_u8(both, low4));
                vst1q_u8((uint8_t *)u + 64 * p + 32 + i, vshrq_n_u8(both, 4));
            }
        return;
    }
    const uint8x16_t sixteen = vdupq_n_u8(16);
    for (int i = 0; i < 32; i += 16) {
        const uint8x16_t fifth = vld1q_u8(q + i);
        for (int p = 0; p < 4; p++) {
            const uint8x16_t both = vld1q_u8(q + 32 + 32 * p + i);
            vst1q_u8((uint8_t *)u + 64 * p + i, vorrq_u8(vandq_u8(both, low4), vandq_u8(vtstq_u8(fifth, vdupq_n_u8((uint8_t)(1 << (2 * p)))), sixteen)));
            vst1q_u8((uint8_t *)u + 64 * p + 32 + i, vorrq_u8(vshrq_n_u8(both, 4), vandq_u8(vtstq_u8(fifth, vdupq_n_u8((uint8_t)(2 << (2 * p)))), sixteen)));
        }
    }
}
#elif defined(EIGHTS)
/* The same with 32 bytes an instruction: a run of 32 small numbers is one vector. (A shift of bytes is a shift of
   16-bit lanes with what came over from the next byte cut off.) */
static inline __attribute__((always_inline)) void unpack(const int kind, const uint8_t *q, int8_t *u) {
#define LOAD(at) _mm256_loadu_si256((const __m256i *)(at))
#define STORE(at, value) _mm256_storeu_si256((__m256i *)(at), value)
    const __m256i low4 = _mm256_set1_epi8(15);
    if (kind == 3) { STORE(u, LOAD(q)); return; }
    if (kind == 2) {
        const __m256i top2 = _mm256_set1_epi8(48), less = _mm256_set1_epi8(32);
        for (int half = 0; half < 2; half++) {
            const __m256i a = LOAD(q + 64 * half), b = LOAD(q + 64 * half + 32), t = LOAD(q + 128 + 32 * half);
            int8_t *to = u + 128 * half;
            STORE(to, _mm256_sub_epi8(_mm256_or_si256(_mm256_and_si256(a, low4), _mm256_and_si256(_mm256_slli_epi16(t, 4), top2)), less));
            STORE(to + 32, _mm256_sub_epi8(_mm256_or_si256(_mm256_and_si256(b, low4), _mm256_and_si256(_mm256_slli_epi16(t, 2), top2)), less));
            STORE(to + 64, _mm256_sub_epi8(_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(a, 4), low4), _mm256_and_si256(t, top2)), less));
            STORE(to + 96, _mm256_sub_epi8(_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(b, 4), low4), _mm256_and_si256(_mm256_srli_epi16(t, 2), top2)), less));
        }
        return;
    }
    if (kind == 4) {
        const __m256i low2 = _mm256_set1_epi8(3), four = _mm256_set1_epi8(4), top = LOAD(q);
        for (int half = 0; half < 2; half++) {
            const __m256i pairs = LOAD(q + 32 + 32 * half);
            for (int pair = 0; pair < 4; pair++) {
                const __m256i bit = _mm256_set1_epi8((char)(1 << (4 * half + pair)));
                const __m256i two = _mm256_and_si256(_mm256_srl_epi16(pairs, _mm_cvtsi32_si128(2 * pair)), low2);
                STORE(u + 128 * half + 32 * pair, _mm256_sub_epi8(_mm256_or_si256(two, _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(top, bit), bit), four)), four));
            }
        }
        return;
    }
    const uint8_t *halves = kind == 1 ? q + 32 : q;
    const __m256i fifth = kind == 1 ? LOAD(q) : _mm256_setzero_si256(), sixteen = _mm256_set1_epi8(16);
    for (int p = 0; p < 4; p++) {
        const __m256i both = LOAD(halves + 32 * p);
        const __m256i first = _mm256_set1_epi8((char)(1 << (2 * p))), second = _mm256_set1_epi8((char)(2 << (2 * p)));
        STORE(u + 64 * p, _mm256_or_si256(_mm256_and_si256(both, low4), _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(fifth, first), first), sixteen)));
        STORE(u + 64 * p + 32, _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(both, 4), low4), _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(fifth, second), second), sixteen)));
    }
}
#else
#define unpack unpack_plain
#endif
void unpack_alone(int kind, const uint8_t *q, int8_t *u) { unpack(kind, q, u); }  /* for setting it against the reference's */

/* One row's weights multiplied out (``cols`` of them): what a token's row of a table kept so is. */
static void runs_row(const runs_t *p, int64_t o, int64_t cols, int32_t *out) {
    const int kind = p->kind;
    const int64_t wide = columns_a_block(kind), blocks = cols / wide, runs = runs_kinds[kind].runs, length = runs_kinds[kind].run;
    for (int64_t b = 0; b < blocks; b++) {
        int8_t u[256];
        unpack(kind, p->small + (o * blocks + b) * runs_kinds[kind].size, u);
        const int64_t D = p->block_scale[o * blocks + b], Dm = p->block_less ? p->block_less[o * blocks + b] : 0;
        for (int64_t r = 0; r < runs; r++) {
            const int64_t by = D * (p->scale ? p->scale[(o * blocks + b) * runs + r] : 1), off = p->less ? Dm * p->less[(o * blocks + b) * runs + r] : 0;
            for (int64_t i = 0; i < length; i++) out[b * wide + r * length + i] = (int32_t)(by * u[r * length + i] - off);
        }
    }
}

void runs_row_alone(const runs_t *p, int64_t o, int64_t cols, int32_t *out) { runs_row(p, o, cols, out); }  /* for setting it against the reference's */

/* -- what a file's numbers are held against where a piece is held ------------------------------------------ */

/* The size of a run's scale: 8 bits read without a sign, so that the least such a number can be has one (128). */
static inline int64_t scale_size(int8_t scale) { return scale < 0 ? -(int64_t)scale : scale; }

/* For each row of a matrix kept in runs, the most its weights can come to together, either way: what
   ``runs.refuse_past_limits`` gives, number for number, and 1 where that refuses the matrix (it is then asked,
   and says what is wrong; ``together`` is nothing to read). The arrays as the file has them, rows x super-blocks
   and rows x super-blocks x ``runs``; ``run_scale`` none where a run has no scale of its own, ``run_less`` and
   ``block_less`` none where it has no offset. ``most``: the most a small number is, either way; ``wide``: the
   most a run may make of one; ``each``: the columns of a super-block.

   A super-block counts for its largest scale with its largest offset, which may be different runs': where that
   passes ``wide`` anywhere among ``at_once`` rows, each super-block of those rows counts for the most a run of
   it makes by itself, as there. Nothing here is added up past 64 bits whatever the arrays hold: a scale's size
   is at most 2^31 and 128, an offset 255, and the sums are taken without a sign. */
static inline __attribute__((always_inline)) int64_t reach_alone(const int32_t *block_scale, const int8_t *run_scale, const uint8_t *run_less, const int32_t *block_less,
        int64_t rows, int64_t blocks, const int64_t runs, int64_t most, int64_t wide, int64_t each, int64_t at_once, int64_t *together) {
    if (at_once < 1) at_once = 1;
    for (int64_t first = 0; first < rows; first += at_once) {
        const int64_t end = first + at_once < rows ? first + at_once : rows;
        int past = 0;
        for (int64_t o = first; o < end; o++) {
            uint64_t sum = 0;
            for (int64_t b = 0; b < blocks; b++) {
                const int64_t at = o * blocks + b, scale = block_scale[at], D = scale < 0 ? -scale : scale;
                int64_t largest = 1, reach;
                if (run_scale) {  /* (in bytes, a super-block's runs side by side: a size is 128 at most) */
                    const int8_t *scales = run_scale + at * runs;
                    uint8_t size = 0;
                    for (int64_t r = 0; r < runs; r++) { const uint8_t one = (uint8_t)scale_size(scales[r]); size = one > size ? one : size; }
                    largest = size;
                }
                reach = D * largest * most;
                if (run_less) {
                    const int64_t less = block_less[at], Dm = less < 0 ? -less : less;
                    const uint8_t *offsets = run_less + at * runs;
                    uint8_t offset = 0;
                    for (int64_t r = 0; r < runs; r++) offset = offsets[r] > offset ? offsets[r] : offset;
                    reach += Dm * offset;
                }
                if (reach > wide) past = 1;
                sum += (uint64_t)reach;
            }
            together[o] = (int64_t)(sum * (uint64_t)each);
        }
        if (past && run_less) {  /* each run by itself */
            past = 0;
            for (int64_t o = first; o < end; o++) {
                uint64_t sum = 0;
                for (int64_t b = 0; b < blocks; b++) {
                    const int64_t at = o * blocks + b, scale = block_scale[at], D = scale < 0 ? -scale : scale, less = block_less[at], Dm = less < 0 ? -less : less;
                    int64_t reach = 0;
                    for (int64_t r = 0; r < runs; r++) {
                        const int64_t one = D * (run_scale ? scale_size(run_scale[at * runs + r]) : 1) * most + Dm * run_less[at * runs + r];
                        if (r == 0 || one > reach) reach = one;
                    }
                    if (reach > wide) past = 1;
                    sum += (uint64_t)reach;
                }
                together[o] = (int64_t)(sum * (uint64_t)each);
            }
        }
        if (past) return 1;
    }
    return 0;
}

/* (A model has tens of thousands of such matrices, each gone through as a piece is held: for the numbers of runs
   to a super-block of the kinds whose runs have scales, the going through is compiled with that number known.) */
int64_t runs_reach_alone(const int32_t *block_scale, const int8_t *run_scale, const uint8_t *run_less, const int32_t *block_less,
                         int64_t rows, int64_t blocks, int64_t runs, int64_t most, int64_t wide, int64_t each, int64_t at_once, int64_t *together) {
    if (runs == 8) return reach_alone(block_scale, run_scale, run_less, block_less, rows, blocks, 8, most, wide, each, at_once, together);
    if (runs == 16) return reach_alone(block_scale, run_scale, run_less, block_less, rows, blocks, 16, most, wide, each, at_once, together);
    return reach_alone(block_scale, run_scale, run_less, block_less, rows, blocks, runs, most, wide, each, at_once, together);
}

/* Whether every row's sum of a product can be ended in 64 bits: 0 where ``runs.refuse_without_room`` takes the
   product, 1 where it refuses it (it is then asked, and says what is wrong). ``reach``: the most a row's sum can
   be, one number for all rows (``reaches`` 1) or one each; ``by``: each row's shift; ``bias``: each row's, or
   none; ``times``, ``shared``, ``back`` as there. Sizes are reckoned without a sign in 64 bits, as there. */
int64_t rows_room_alone(const int64_t *reach, int64_t reaches, const int64_t *by, const int64_t *bias, int64_t n, int64_t times, int64_t shared, int64_t back) {
    const uint64_t limit = INT64_MAX;
    uint64_t product = 0;  /* (what a stream's share of a sum may come to before it is shifted by ``back``; asked only where a sum is shared) */
    if (shared > 1) {
        if (back < -62 || back > 63) return n > 0;
        product = back > 0 ? limit - ((uint64_t)1 << (back - 1)) : (((uint64_t)1 << 62) - 1) >> -back;
    }
    for (int64_t i = 0; i < n; i++) {
        const int64_t shift_by = by[i], most_be = reach[reaches == 1 ? 0 : i];
        if (shift_by < -62 || shift_by > 63 || most_be < 0) return 1;
        uint64_t most = (uint64_t)most_be;
        if (bias) most += bias[i] < 0 ? (uint64_t)(~bias[i]) + 1 : (uint64_t)bias[i];  /* (never past 2^64: a reach is below 2^63) */
        if (times > 1) {
            if (most > limit / (uint64_t)times) return 1;
            most *= (uint64_t)times;
        }
        const int down = shift_by > 0;
        const uint64_t half = down ? (uint64_t)1 << (shift_by - 1) : 0, room = down ? limit - half : limit >> -shift_by;
        if (most > room) return 1;
        if (shared > 1) {
            const uint64_t after = down ? (most + half) >> shift_by : most << -shift_by;
            if (after > product / (uint64_t)shared) return 1;
        }
    }
    return 0;
}

/* A row's sums against up to four positions, the plain way: any kind, any processor. */
static void runs_plain(const runs_t *p, int64_t o, int64_t cols, const int8_t *v, const int32_t *steps, const int32_t *offs, int64_t count, int64_t *total) {
    const int kind = p->kind;
    const int64_t wide = columns_a_block(kind), blocks = cols / wide, runs = runs_kinds[kind].runs, length = runs_kinds[kind].run, groups = cols / RUNS_OF_VALUES;
    for (int64_t k = 0; k < count; k++) total[k] = 0;
    for (int64_t b = 0; b < blocks; b++) {
        int8_t u[256];
        unpack_plain(kind, p->small + (o * blocks + b) * runs_kinds[kind].size, u);
        for (int64_t k = 0; k < count; k++) {
            const int8_t *n = v + k * cols + b * wide;
            int64_t sum = 0, taken = 0;
            for (int64_t r = 0; r < runs; r++) {
                const int64_t g = (b * wide + r * length) / RUNS_OF_VALUES;
                int32_t part = 0;
                for (int64_t i = 0; i < length; i++) part += (int32_t)u[r * length + i] * (int32_t)n[r * length + i];
                if (p->scale) part *= p->scale[(o * blocks + b) * runs + r];
                sum += (int64_t)part * steps[k * groups + g];
                if (p->less) taken += (int64_t)p->less[(o * blocks + b) * runs + r] * offs[k * groups + g];
            }
            total[k] += p->block_scale[o * blocks + b] * sum - (p->block_less ? p->block_less[o * blocks + b] * taken : 0);
        }
    }
}
#ifdef DOT8
/* Four runs' sums, each gathered in the four lanes of one vector, as one vector of the four. */
static inline __attribute__((always_inline)) int32x4_t four_sums(int32x4_t a, int32x4_t b, int32x4_t c, int32x4_t d) {
    return vpaddq_s32(vpaddq_s32(a, b), vpaddq_s32(c, d));
}
/* Kinds 0 and 1: 8 runs of 32 to a super-block, each run with a step of its own; with offsets. */
static inline __attribute__((always_inline)) void runs_eights(const int kind, const runs_t *p, int64_t o, int64_t cols, const int8_t *v, const int32_t *steps, const int32_t *offs,
                                                              int64_t count, int64_t *total) {
    const int64_t blocks = cols / 256, groups = cols / RUNS_OF_VALUES, size = runs_kinds[kind].size;
    const uint8_t *q = p->small + o * blocks * size, *m = p->less + o * blocks * 8;
    const int8_t *sc = p->scale + o * blocks * 8;
    const int32_t *D = p->block_scale + o * blocks, *Dm = p->block_less + o * blocks;
    for (int64_t k = 0; k < count; k++) total[k] = 0;
    for (int64_t b = 0; b < blocks; b++) {
        int8_t u[256];
        unpack(kind, q + b * size, u);
        const int16x8_t scales = vmovl_s8(vld1_s8(sc + 8 * b));
        const int32x4_t sc_low = vmovl_s16(vget_low_s16(scales)), sc_high = vmovl_high_s16(scales);
        const uint16x8_t offsets = vmovl_u8(vld1_u8(m + 8 * b));
        const int32x4_t m_low = vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(offsets))), m_high = vreinterpretq_s32_u32(vmovl_high_u16(offsets));
        for (int64_t k = 0; k < count; k++) {
            const int8_t *n = v + k * cols + 256 * b;
            const int32_t *st = steps + k * groups + 8 * b, *off = offs + k * groups + 8 * b;
            int32x4_t t[8];
            for (int r = 0; r < 8; r++)
                t[r] = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(u + 32 * r), vld1q_s8(n + 32 * r)), vld1q_s8(u + 32 * r + 16), vld1q_s8(n + 32 * r + 16));
            const int32x4_t low = vmulq_s32(four_sums(t[0], t[1], t[2], t[3]), sc_low), high = vmulq_s32(four_sums(t[4], t[5], t[6], t[7]), sc_high);
            const int32x4_t s_low = vld1q_s32(st), s_high = vld1q_s32(st + 4);
            int64x2_t sum = vmull_s32(vget_low_s32(low), vget_low_s32(s_low));
            sum = vmlal_high_s32(sum, low, s_low);
            sum = vmlal_s32(sum, vget_low_s32(high), vget_low_s32(s_high));
            sum = vmlal_high_s32(sum, high, s_high);
            const int32_t taken = vaddvq_s32(vmlaq_s32(vmulq_s32(m_low, vld1q_s32(off)), m_high, vld1q_s32(off + 4)));
            total[k] += (int64_t)D[b] * vaddvq_s64(sum) - (int64_t)Dm[b] * taken;
        }
    }
}
/* Kinds 2 and 4: 16 runs of 16 to a super-block, two of them to a step. */
static inline __attribute__((always_inline)) void runs_sixteens(const int kind, const runs_t *p, int64_t o, int64_t cols, const int8_t *v, const int32_t *steps, int64_t count, int64_t *total) {
    const int64_t blocks = cols / 256, groups = cols / RUNS_OF_VALUES, size = runs_kinds[kind].size;
    const uint8_t *q = p->small + o * blocks * size;
    const int8_t *sc = p->scale + o * blocks * 16;
    const int32_t *D = p->block_scale + o * blocks;
    for (int64_t k = 0; k < count; k++) total[k] = 0;
    for (int64_t b = 0; b < blocks; b++) {
        int8_t u[256];
        unpack(kind, q + b * size, u);
        const int8x16_t scales = vld1q_s8(sc + 16 * b);
        const int16x8_t first = vmovl_s8(vget_low_s8(scales)), second = vmovl_high_s8(scales);
        const int32x4_t sc4[4] = {vmovl_s16(vget_low_s16(first)), vmovl_high_s16(first), vmovl_s16(vget_low_s16(second)), vmovl_high_s16(second)};
        for (int64_t k = 0; k < count; k++) {
            const int8_t *n = v + k * cols + 256 * b;
            const int32_t *st = steps + k * groups + 8 * b;
            int64x2_t sum = vdupq_n_s64(0);
            for (int four = 0; four < 4; four++) {  /* four runs of 16: two steps */
                int32x4_t t[4];
                for (int r = 0; r < 4; r++) t[r] = vdotq_s32(vdupq_n_s32(0), vld1q_s8(u + 64 * four + 16 * r), vld1q_s8(n + 64 * four + 16 * r));
                const int32x4_t parts = vmulq_s32(four_sums(t[0], t[1], t[2], t[3]), sc4[four]);
                const int32x2_t two = vld1_s32(st + 2 * four);
                const int32x4_t by = vcombine_s32(vdup_lane_s32(two, 0), vdup_lane_s32(two, 1));
                sum = vmlal_s32(sum, vget_low_s32(parts), vget_low_s32(by));
                sum = vmlal_high_s32(sum, parts, by);
            }
            total[k] += (int64_t)D[b] * vaddvq_s64(sum);
        }
    }
}
/* Kind 3: a run of 32 with a scale of its own. A run's sum times its step fits 32 bits (128 * 127 * 32 * 259). */
static inline __attribute__((always_inline)) void runs_bytes(const runs_t *p, int64_t o, int64_t cols, const int8_t *v, const int32_t *steps, int64_t count, int64_t *total) {
    const int64_t groups = cols / RUNS_OF_VALUES;
    const int8_t *q = (const int8_t *)p->small + o * cols;
    const int32_t *D = p->block_scale + o * groups;
    for (int64_t k = 0; k < count; k++) {
        const int8_t *n = v + k * cols;
        const int32_t *st = steps + k * groups;
        int64x2_t sum = vdupq_n_s64(0);
        int64_t g = 0, rest = 0;
        for (; g + 4 <= groups; g += 4) {
            int32x4_t t[4];
            for (int r = 0; r < 4; r++)
                t[r] = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(q + 32 * (g + r)), vld1q_s8(n + 32 * (g + r))), vld1q_s8(q + 32 * (g + r) + 16), vld1q_s8(n + 32 * (g + r) + 16));
            const int32x4_t parts = vmulq_s32(four_sums(t[0], t[1], t[2], t[3]), vld1q_s32(st + g)), by = vld1q_s32(D + g);
            sum = vmlal_s32(sum, vget_low_s32(parts), vget_low_s32(by));
            sum = vmlal_high_s32(sum, parts, by);
        }
        for (; g < groups; g++) {
            int32_t part = 0;
            for (int i = 0; i < 32; i++) part += (int32_t)q[32 * g + i] * (int32_t)n[32 * g + i];
            rest += (int64_t)(part * st[g]) * D[g];
        }
        total[k] = vaddvq_s64(sum) + rest;
    }
}
#endif
#ifdef EIGHTS
/* 32 small numbers against 32 values: eight 32-bit sums of four products each. The instruction multiplies bytes
   without a sign by bytes with one, so the small numbers are given without theirs and the values with those signs
   on them (a small number of -128 is 128 without its sign; a value is never -128). Two products fit 16 bits
   (twice 128 x 127). */
static inline __attribute__((always_inline)) __m256i sums_of_bytes(const int8_t *small, const int8_t *values) {
    const __m256i u = LOAD(small), n = LOAD(values), bare = _mm256_abs_epi8(u), with_signs = _mm256_sign_epi8(n, u);
#if defined(__AVXVNNI__)
    return _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), bare, with_signs);
#else
    return _mm256_madd_epi16(_mm256_maddubs_epi16(bare, with_signs), _mm256_set1_epi16(1));
#endif
}
/* Four vectors of eight sums, each added up: the four as one vector of four. */
static inline __attribute__((always_inline)) __m128i four_wide_sums(__m256i a, __m256i b, __m256i c, __m256i d) {
    const __m256i all = _mm256_hadd_epi32(_mm256_hadd_epi32(a, b), _mm256_hadd_epi32(c, d));
    return _mm_add_epi32(_mm256_castsi256_si128(all), _mm256_extracti128_si256(all, 1));
}
/* Eight 32-bit numbers times eight others, each product taken in 64 bits, added up. */
static inline __attribute__((always_inline)) int64_t wide_products(__m256i x, __m256i y) {
    const __m256i both = _mm256_add_epi64(_mm256_mul_epi32(x, y), _mm256_mul_epi32(_mm256_srli_epi64(x, 32), _mm256_srli_epi64(y, 32)));
    const __m128i two = _mm_add_epi64(_mm256_castsi256_si128(both), _mm256_extracti128_si256(both, 1));
    return _mm_cvtsi128_si64(two) + _mm_extract_epi64(two, 1);
}
static inline __attribute__((always_inline)) int32_t eight_added(__m256i x) {
    const __m128i four = _mm_add_epi32(_mm256_castsi256_si128(x), _mm256_extracti128_si256(x, 1)), two = _mm_add_epi32(four, _mm_srli_si128(four, 8));
    return _mm_cvtsi128_si32(two) + _mm_extract_epi32(two, 1);
}
/* Kinds 0 and 1: 8 runs of 32 to a super-block, each run with a step of its own; with offsets. */
static inline __attribute__((always_inline)) void runs_eights(const int kind, const runs_t *p, int64_t o, int64_t cols, const int8_t *v, const int32_t *steps, const int32_t *offs,
                                                              int64_t count, int64_t *total) {
    const int64_t blocks = cols / 256, groups = cols / RUNS_OF_VALUES, size = runs_kinds[kind].size;
    const uint8_t *q = p->small + o * blocks * size, *m = p->less + o * blocks * 8;
    const int8_t *sc = p->scale + o * blocks * 8;
    const int32_t *D = p->block_scale + o * blocks, *Dm = p->block_less + o * blocks;
    for (int64_t k = 0; k < count; k++) total[k] = 0;
    for (int64_t b = 0; b < blocks; b++) {
        int8_t u[256];
        unpack(kind, q + b * size, u);
        const __m256i scales = _mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(sc + 8 * b))), offsets = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(m + 8 * b)));
        for (int64_t k = 0; k < count; k++) {
            const int8_t *n = v + k * cols + 256 * b;
            __m256i t[8];
            for (int r = 0; r < 8; r++) t[r] = sums_of_bytes(u + 32 * r, n + 32 * r);
            const __m256i sums = _mm256_inserti128_si256(_mm256_castsi128_si256(four_wide_sums(t[0], t[1], t[2], t[3])), four_wide_sums(t[4], t[5], t[6], t[7]), 1);
            const int64_t sum = wide_products(_mm256_mullo_epi32(sums, scales), LOAD(steps + k * groups + 8 * b));
            const int32_t taken = eight_added(_mm256_mullo_epi32(offsets, LOAD(offs + k * groups + 8 * b)));
            total[k] += (int64_t)D[b] * sum - (int64_t)Dm[b] * taken;
        }
    }
}
/* Kinds 2 and 4: 16 runs of 16 to a super-block, two of them to a step. A vector of eight sums holds two runs, four sums
   each; four such vectors added up come as runs 0, 2, 4, 6, then 1, 3, 5, 7, and the scales are put in that order. */
static inline __attribute__((always_inline)) void runs_sixteens(const int kind, const runs_t *p, int64_t o, int64_t cols, const int8_t *v, const int32_t *steps, int64_t count, int64_t *total) {
    const int64_t blocks = cols / 256, groups = cols / RUNS_OF_VALUES, size = runs_kinds[kind].size;
    const uint8_t *q = p->small + o * blocks * size;
    const int8_t *sc = p->scale + o * blocks * 16;
    const int32_t *D = p->block_scale + o * blocks;
    const __m256i order = _mm256_setr_epi32(0, 2, 4, 6, 1, 3, 5, 7);
    for (int64_t k = 0; k < count; k++) total[k] = 0;
    for (int64_t b = 0; b < blocks; b++) {
        int8_t u[256];
        unpack(kind, q + b * size, u);
        __m256i scales[2];
        for (int half = 0; half < 2; half++)
            scales[half] = _mm256_permutevar8x32_epi32(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(sc + 16 * b + 8 * half))), order);
        for (int64_t k = 0; k < count; k++) {
            const int8_t *n = v + k * cols + 256 * b;
            const int32_t *st = steps + k * groups + 8 * b;
            int64_t sum = 0;
            for (int half = 0; half < 2; half++) {  /* eight runs of 16: four steps */
                __m256i t[4];
                for (int r = 0; r < 4; r++) t[r] = sums_of_bytes(u + 128 * half + 32 * r, n + 128 * half + 32 * r);
                const __m256i sums = _mm256_hadd_epi32(_mm256_hadd_epi32(t[0], t[1]), _mm256_hadd_epi32(t[2], t[3]));
                sum += wide_products(_mm256_mullo_epi32(sums, scales[half]), _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)(st + 4 * half))));
            }
            total[k] += (int64_t)D[b] * sum;
        }
    }
}
/* Kind 3: a run of 32 with a scale of its own. A run's sum times its step fits 32 bits (128 * 127 * 32 * 259). */
static inline __attribute__((always_inline)) void runs_bytes(const runs_t *p, int64_t o, int64_t cols, const int8_t *v, const int32_t *steps, int64_t count, int64_t *total) {
    const int64_t groups = cols / RUNS_OF_VALUES;
    const int8_t *q = (const int8_t *)p->small + o * cols;
    const int32_t *D = p->block_scale + o * groups;
    for (int64_t k = 0; k < count; k++) {
        const int8_t *n = v + k * cols;
        const int32_t *st = steps + k * groups;
        __m128i sum = _mm_setzero_si128();
        int64_t g = 0, rest = 0;
        for (; g + 4 <= groups; g += 4) {
            const __m128i sums = four_wide_sums(sums_of_bytes(q + 32 * g, n + 32 * g), sums_of_bytes(q + 32 * g + 32, n + 32 * g + 32),
                                                sums_of_bytes(q + 32 * g + 64, n + 32 * g + 64), sums_of_bytes(q + 32 * g + 96, n + 32 * g + 96));
            const __m128i parts = _mm_mullo_epi32(sums, _mm_loadu_si128((const __m128i *)(st + g))), by = _mm_loadu_si128((const __m128i *)(D + g));
            sum = _mm_add_epi64(sum, _mm_add_epi64(_mm_mul_epi32(parts, by), _mm_mul_epi32(_mm_srli_epi64(parts, 32), _mm_srli_epi64(by, 32))));
        }
        for (; g < groups; g++) {
            int32_t part = 0;
            for (int i = 0; i < 32; i++) part += (int32_t)q[32 * g + i] * (int32_t)n[32 * g + i];
            rest += (int64_t)(part * st[g]) * D[g];
        }
        total[k] = _mm_cvtsi128_si64(sum) + _mm_extract_epi64(sum, 1) + rest;
    }
}
#endif
/* A row against up to four positions, the way this processor does that kind. */
static inline void runs_row_sums(const runs_t *p, int dot8, int64_t o, int64_t cols, const int8_t *v, const int32_t *steps, const int32_t *offs, int64_t count, int64_t *total) {
#if defined(DOT8) || defined(EIGHTS)
    if (dot8) {
        if (p->kind == 0) runs_eights(0, p, o, cols, v, steps, offs, count, total);
        else if (p->kind == 1) runs_eights(1, p, o, cols, v, steps, offs, count, total);
        else if (p->kind == 2) runs_sixteens(2, p, o, cols, v, steps, count, total);
        else if (p->kind == 4) runs_sixteens(4, p, o, cols, v, steps, count, total);
        else runs_bytes(p, o, cols, v, steps, count, total);
        return;
    }
#endif
    (void)dot8;
    runs_plain(p, o, cols, v, steps, offs, count, total);
}
/* Rows ``first`` up to ``last`` of a product kept in runs. The positions go a few at a time against all the rows,
   as the 8-bit rows' do; a row's super-block is unpacked once for the four positions it is summed against. */
static void rows_in_runs(const product_t *p, const sums_t *s, int64_t *out, int64_t step, int64_t first, int64_t last) {
    const int64_t cols = p->cols, groups = cols / RUNS_OF_VALUES, block = s->block > 0 ? s->block : s->n;
    for (int64_t b = 0; b < s->n; b += block) {
        const int64_t end = b + block < s->n ? b + block : s->n;
        for (int64_t o = first; o < last; o++)
            for (int64_t j = b; j < end; j += 4) {
                const int64_t count = end - j < 4 ? end - j : 4;
                int64_t total[4];
                runs_row_sums(p->runs, s->dot8, o, cols, s->high + j * cols, s->steps + j * groups, s->offs ? s->offs + j * groups : 0, count, total);
                for (int64_t k = 0; k < count; k++) out[(j + k) * step + o] = finish8(p, o, total[k]);
            }
    }
}
static inline void rows_of_one(const product_t *p, const sums_t *s, int64_t *out, int64_t step, int64_t first, int64_t last) {
    if (p->runs) rows_in_runs(p, s, out, step, first, last); else rows8(p, s, out, step, first, last);
}

static void rows2(const sums_t *s, int64_t first, int64_t last) {  /* rows of the first product, then of the second, as one run of rows */
    const int64_t outs = s->p->outs;
    if (first < outs) rows_of_one(s->p, s, s->out, s->step, first, last < outs ? last : outs);
    if (last > outs) rows_of_one(s->p2, s, s->out2, s->step2, first > outs ? first - outs : 0, last - outs);
}

typedef struct { const sums_t *s; int64_t all, some; atomic_long *next; } rows_share_t;
static void rows_share(void *given, int64_t part, int64_t parts) {
    const rows_share_t *r = given;
    (void)part; (void)parts;
    for (int64_t first; (first = atomic_fetch_add(r->next, r->some)) < r->all; )
        rows2(r->s, first, first + r->some < r->all ? first + r->some : r->all);
}

/* Calls that hand nothing out, for seeing what a hand-out itself costs. */
static void nothing(void *given, int64_t part, int64_t parts) { (void)given; (void)part; (void)parts; }
void hand_out_nothing(const model_t *m, int parts, int64_t times) {
    for (int64_t n = 0; n < times; n++) hand_out(m, parts, nothing, 0);
}

/* -- the same sums in the processor's matrix unit -----------------------------------------------------
   Written for a unit whose vectors hold 8 64-bit numbers (the way says no otherwise). The models it has run on
   have rows in multiples of 64 everywhere, so a last block of fewer rows has not been through it with real ones. */
#ifdef UNIT8
__arm_locally_streaming static int64_t unit_lanes(void) { return (int64_t)svcntd(); }
#endif

/* One instruction adds, for 16 positions and 16 rows at once, the products of 4 columns into a
   16 x 16 square of 32-bit sums; four squares are kept, for 64 rows. A square holds a run's sums (1024 columns of
   127 * 127 at most), so at the end of each run the squares are read out, multiplied back by each position's
   step for that run in 64 bits, and started again. Runs and columns have to come in fours. */
#ifdef UNIT8
typedef struct { const product_t *p; const int8_t *laid; const int32_t *steps; int64_t n, run; int64_t *out; int64_t step; atomic_long *next; int64_t some; } unit8_t;

/* The squares of one run for 64 rows and every position (16 at a time), read out: ``got`` holds, for each position,
   the 64 rows' sums. Nothing but the unit's own instructions is in here, and the unit's mode is entered once for
   all the positions: whatever else is done in that mode is done by the unit, slowly, while the threads that share
   it wait; and going in and out of it for every 16 positions costs a long reading more than that saves. */
__arm_new("za") __arm_locally_streaming
static void unit8_squares(const int8_t *w0, const int8_t *laid, int64_t quads, int64_t from, int64_t to, int64_t n, int32_t *got) {
    const svbool_t all8 = svptrue_b8(), all32 = svptrue_b32();
    const int8_t *w1 = w0 + quads * 64, *w2 = w1 + quads * 64, *w3 = w2 + quads * 64;
    for (int64_t j = 0; j < n; j += 16) {
        const int8_t *x = laid + j / 16 * quads * 64;
        const int64_t here = j + 16 < n ? 16 : n - j;
        int32_t *mine = got + j * 64;
        svzero_za();
        for (int64_t q = from; q < to; q++) {
            const svint8_t v = svld1_s8(all8, x + q * 64);
            svmopa_za32_s8_m(0, all8, all8, v, svld1_s8(all8, w0 + q * 64)); svmopa_za32_s8_m(1, all8, all8, v, svld1_s8(all8, w1 + q * 64));
            svmopa_za32_s8_m(2, all8, all8, v, svld1_s8(all8, w2 + q * 64)); svmopa_za32_s8_m(3, all8, all8, v, svld1_s8(all8, w3 + q * 64));
        }
        for (uint32_t i = 0; i < (uint32_t)here; i++) {
            svst1_hor_za32(0, i, all32, mine + i * 64); svst1_hor_za32(1, i, all32, mine + i * 64 + 16);
            svst1_hor_za32(2, i, all32, mine + i * 64 + 32); svst1_hor_za32(3, i, all32, mine + i * 64 + 48);
        }
    }
}

/* A run's sums of one position multiplied back by that position's step for the run, added to what the runs
   before left, and after the last run ended as every row's sum is (the bias, then the shift, halves upward: one
   instruction shifts each row by its own count either way, and rounds so where it shifts down): on the
   processor's own vectors, two rows at a time, by whichever thread read the squares out, while another has the
   unit. ``o0``: the first of these rows in the product. */
static inline void unit8_ended(const int32_t *got, int64_t by, int64_t *to, int64_t rows, int first, int final, const product_t *p, int64_t o0) {
    const int32x2_t step = vdup_n_s32((int32_t)by);
    int64_t k = 0;
    for (; k + 2 <= rows; k += 2) {
        int64x2_t v = vmull_s32(vld1_s32(got + k), step);
        if (!first) v = vaddq_s64(v, vld1q_s64(to + k));
        if (final) {
            if (p->bias) v = vaddq_s64(v, vld1q_s64(p->bias + o0 + k));
            v = vrshlq_s64(v, vnegq_s64(vmovl_s32(vld1_s32(p->by + o0 + k))));
        }
        vst1q_s64(to + k, v);
    }
    for (; k < rows; k++) {
        const int64_t v = (int64_t)got[k] * by + (first ? 0 : to[k]);
        to[k] = final ? finish8(p, o0 + k, v) : v;
    }
}

/* The squares of a run for one block of rows, read out and waiting to be ended. */
typedef struct { const int32_t *got; int64_t g, o0, rows; int first, final; } read_out_t;
static inline void unit8_end(const unit8_t *u, const read_out_t *r, int64_t groups) {
    for (int64_t j = 0; j < u->n; j++)
        unit8_ended(r->got + j * 64, u->steps[j * groups + r->g], u->out + j * u->step + r->o0, r->rows, r->first, r->final, u->p, r->o0);
}

static void unit8_rows(void *given, int64_t part, int64_t parts) {
    const unit8_t *u = given;
    const product_t *p = u->p;
    const int64_t cols = p->cols, quads = cols / 4, run = u->run, groups = (cols + run - 1) / run;
    const int64_t blocks = (p->outs + 63) / 64;
    const size_t each = (size_t)((u->n + 15) / 16 * 16) * 64;
    const int late = u->n <= 16;  /* one stay reads out one lot of 16 positions: all of it is fresh when the stay is over */
    int32_t *got = malloc(sizeof(int32_t) * each * (late ? 2 : 1));  /* this thread's own: a run's sums, and where late the run's before it */
    read_out_t before = {0};
    int which = 0;
    (void)part; (void)parts;
    /* A run of columns at a time over the blocks of rows taken, so that what one square reads of the weights is
       short and is read again for the next 16 positions; a position's sums wait in ``out`` between runs.

       What the unit has just read out is waited for if it is read straight away (timed with the unit alone: 16
       positions' sums of a run read at once took as long as the run's squares, whatever was then done with
       them; the same sums read one run later, a tenth of that). Where a stay reads out more than 16 positions
       only its last lot is fresh, and that is ended last, after the others: nothing waits. Where it reads out
       one lot, that lot is ended after the unit's next stay instead, and only the last of all at once. */
    for (int64_t first; (first = atomic_fetch_add(u->next, u->some)) < blocks; ) {  /* see TAKING */
        const int64_t last = first + u->some < blocks ? first + u->some : blocks;
        for (int64_t g = 0, lo = 0; lo < cols; g++, lo += run) {
            const int64_t hi = lo + run < cols ? lo + run : cols;
            for (int64_t b = first; b < last; b++) {
                const int8_t *w0 = (const int8_t *)p->laid + b * 4 * quads * 64;
                const int64_t o0 = b * 64;
                int32_t *mine = got + which * each;
                const read_out_t now = {mine, g, o0, o0 + 64 < p->outs ? 64 : p->outs - o0, g == 0, hi == cols};
                unit8_squares(w0, u->laid, quads, lo / 4, hi / 4, u->n, mine);
                if (!late) { unit8_end(u, &now, groups); continue; }
                if (before.got) unit8_end(u, &before, groups);
                before = now;
                which ^= 1;
            }
        }
    }
    if (before.got) unit8_end(u, &before, groups);
    free(got);
}

/* ``laid``: the positions in lots of 16, and for each 4 columns the 16 positions' 4 values side by side (64
   bytes). Four positions' values of 16 columns are turned at a time into those 4 groups of columns' four
   positions each, and a lot's 64 bytes of a group are written together, by one thread: a thread has a stretch
   of the columns, of every lot. (Written a position at a time, each position's thread wrote 4 bytes of every
   64, into what the other positions' threads were writing.) The places past the last position, in a last lot
   that is not full, hold nothing. */
typedef struct { const int8_t *v; int64_t n, cols; int8_t *laid; } lay_t;
/* Sixteen rows of 8-bit numbers (``of``; 0: a row of nothing) side by side: for each 4 columns from the group
   ``from`` up to ``to``, the sixteen rows' 4 numbers together (64 bytes, at out + 64 times the group). Four rows'
   numbers of 16 columns are turned at a time into those 4 groups' four rows each. */
static inline void side_by_side(const int8_t *const *of, int64_t from, int64_t to, int8_t *out) {
    const int32x4_t nothing = vdupq_n_s32(0);
    int64_t q = from;
    for (; q + 4 <= to; q += 4)
        for (int64_t i = 0; i < 16; i += 4) {
            const int32x4_t r0 = of[i] ? vreinterpretq_s32_s8(vld1q_s8(of[i] + 4 * q)) : nothing, r1 = of[i + 1] ? vreinterpretq_s32_s8(vld1q_s8(of[i + 1] + 4 * q)) : nothing;
            const int32x4_t r2 = of[i + 2] ? vreinterpretq_s32_s8(vld1q_s8(of[i + 2] + 4 * q)) : nothing, r3 = of[i + 3] ? vreinterpretq_s32_s8(vld1q_s8(of[i + 3] + 4 * q)) : nothing;
            const int32x4_t a = vzip1q_s32(r0, r2), b = vzip2q_s32(r0, r2), c = vzip1q_s32(r1, r3), d = vzip2q_s32(r1, r3);
            int8_t *at = out + q * 64 + i * 4;
            vst1q_s8(at, vreinterpretq_s8_s32(vzip1q_s32(a, c))); vst1q_s8(at + 64, vreinterpretq_s8_s32(vzip2q_s32(a, c)));
            vst1q_s8(at + 128, vreinterpretq_s8_s32(vzip1q_s32(b, d))); vst1q_s8(at + 192, vreinterpretq_s8_s32(vzip2q_s32(b, d)));
        }
    for (; q < to; q++)  /* groups of columns that do not come in fours */
        for (int64_t i = 0; i < 16; i++) {
            if (of[i]) memcpy(out + q * 64 + i * 4, of[i] + q * 4, 4);
            else memset(out + q * 64 + i * 4, 0, 4);
        }
}
static void lay_share(void *given, int64_t part, int64_t parts) {
    const lay_t *l = given;
    const int64_t quads = l->cols / 4, lots = (l->n + 15) / 16;
    const int64_t from = quads * part / parts / 4 * 4, to = part + 1 == parts ? quads : quads * (part + 1) / parts / 4 * 4;
    for (int64_t lot = 0; lot < lots; lot++) {
        const int8_t *of[16];  /* each position's values, or 0 for a place past the last */
        for (int64_t i = 0; i < 16; i++) of[i] = lot * 16 + i < l->n ? l->v + (lot * 16 + i) * l->cols : 0;
        side_by_side(of, from, to, l->laid + lot * quads * 64);
    }
}
static void lay_unit8(const model_t *m, const int8_t *v, int64_t n, int64_t cols, int8_t *laid) {
    lay_t l = {v, n, cols, laid};
    const int64_t most = cols / 4 / 64 > 0 ? cols / 4 / 64 : 1;  /* a thread's stretch is of 64 groups of columns at least */
    hand_out(m, n * cols < m->least / 16 ? 1 : (m->threads < most ? m->threads : most), lay_share, &l);
}
static void product_unit8(const model_t *m, const product_t *p, const int8_t *laid, const int32_t *steps, int64_t n, int64_t *out, int64_t step) {
    const int64_t blocks = (p->outs + 63) / 64;
    int64_t parts = m->threads < 1 ? 1 : m->threads;
    if (parts > blocks) parts = blocks;
    if (p->outs * p->cols * n < m->least) parts = 1;
    atomic_long next = 0;
    unit8_t u = {p, laid, steps, n, m->run, out, step, &next, TAKING(blocks, parts)};
    hand_out(m, parts, unit8_rows, &u);
}
static void sums_unit8(const model_t *m, const product_t *p, const product_t *p2, const given_t *g) {
    int8_t *laid = room_for(g->room, 0, (size_t)((g->n + 15) / 16) * (p->cols / 4) * 64);
    lay_unit8(m, g->high, g->n, p->cols, laid);
    product_unit8(m, p, laid, g->steps, g->n, g->out, g->step);
    if (p2) product_unit8(m, p2, laid, g->steps, g->n, g->out2, g->step2);
}
static int takes_unit8(int64_t run) { return run > 0 && run % 4 == 0 && unit_lanes() == 8; }  /* squares of 16 by 16 */
#endif

#if defined(DOT8) || defined(EIGHTS)
/* -- 8-bit sums, sixteen rows against four positions ---------------------------------------------------
   A row at a time against four positions carries four sums; carrying sixteen at once (16 rows against 4
   positions) was twice as fast a core on the two processors it was timed on, probably because each sum has to
   wait for the instruction before it. The weights are laid out as for the matrix unit's 8-bit sums (for each 4
   columns, the 16 rows' 4 weights side by side), so that one instruction takes 4 rows' weights against 4 columns
   of one position: the idea of the "c4" kernels in XNNPACK. Each run of columns is added up in 32 bits (a run's
   sum is far below 2^31) and multiplied back by what the position's run was divided by in 64. */
#ifdef DOT8
typedef int32x4_t sixteen_t[16];  /* for each of 4 positions, the 16 rows' sums */
#define SIXTEEN(lane) do { \
    const int8x16_t w0 = vld1q_s8(w), w1 = vld1q_s8(w + 16), w2 = vld1q_s8(w + 32), w3 = vld1q_s8(w + 48); w += 64; \
    a00 = vdotq_laneq_s32(a00, w0, x0, lane); a01 = vdotq_laneq_s32(a01, w1, x0, lane); a02 = vdotq_laneq_s32(a02, w2, x0, lane); a03 = vdotq_laneq_s32(a03, w3, x0, lane); \
    if (count > 1) { a10 = vdotq_laneq_s32(a10, w0, x1, lane); a11 = vdotq_laneq_s32(a11, w1, x1, lane); a12 = vdotq_laneq_s32(a12, w2, x1, lane); a13 = vdotq_laneq_s32(a13, w3, x1, lane); } \
    if (count > 2) { a20 = vdotq_laneq_s32(a20, w0, x2, lane); a21 = vdotq_laneq_s32(a21, w1, x2, lane); a22 = vdotq_laneq_s32(a22, w2, x2, lane); a23 = vdotq_laneq_s32(a23, w3, x2, lane); } \
    if (count > 3) { a30 = vdotq_laneq_s32(a30, w0, x3, lane); a31 = vdotq_laneq_s32(a31, w1, x3, lane); a32 = vdotq_laneq_s32(a32, w2, x3, lane); a33 = vdotq_laneq_s32(a33, w3, x3, lane); } } while (0)
static inline int8x16_t four_bytes(const int8_t *from) { int32_t four; memcpy(&four, from, 4); return vreinterpretq_s8_s32(vdupq_n_s32(four)); }
/* ``quads`` groups of 4 columns: the 16 rows' weights (64 bytes a group) against ``count`` positions' values (1 to
   4 of them, 4 bytes a group each; said outright where this is called, so that each count is a loop of its own
   that sums for no position more than there are). ``got``: for each position, the 16 rows' sums. */
static inline __attribute__((always_inline)) void sixteen_by(const int count, const int8_t *w, const int8_t *v0, const int8_t *v1, const int8_t *v2, const int8_t *v3, int64_t quads, sixteen_t got) {
    const int32x4_t z = vdupq_n_s32(0);
    int32x4_t a00 = z, a01 = z, a02 = z, a03 = z, a10 = z, a11 = z, a12 = z, a13 = z, a20 = z, a21 = z, a22 = z, a23 = z, a30 = z, a31 = z, a32 = z, a33 = z;
    int64_t q = 0;
    for (; q + 4 <= quads; q += 4) {
        const int8x16_t x0 = vld1q_s8(v0 + 4 * q), x1 = vld1q_s8(v1 + 4 * q), x2 = vld1q_s8(v2 + 4 * q), x3 = vld1q_s8(v3 + 4 * q);
        SIXTEEN(0); SIXTEEN(1); SIXTEEN(2); SIXTEEN(3);
    }
    for (; q < quads; q++) {  /* the end of a run: 4 columns at a time, read as no more than there are */
        const int8x16_t x0 = four_bytes(v0 + 4 * q), x1 = four_bytes(v1 + 4 * q), x2 = four_bytes(v2 + 4 * q), x3 = four_bytes(v3 + 4 * q);
        SIXTEEN(0);
    }
    got[0] = a00; got[1] = a01; got[2] = a02; got[3] = a03; got[4] = a10; got[5] = a11; got[6] = a12; got[7] = a13;
    got[8] = a20; got[9] = a21; got[10] = a22; got[11] = a23; got[12] = a30; got[13] = a31; got[14] = a32; got[15] = a33;
}
#else
/* The same on a processor whose instruction adds four products of unsigned bytes by signed ones into each 32-bit
   lane: the values are given without their signs and the weights with the values' signs on them (neither is ever
   -128, so nothing is lost). Where there is no such instruction, two do it: pairs of products into 16 bits (twice
   127 x 127 fits), then pairs of those into 32. */
typedef int32_t sixteen_t[4][16];
static inline __attribute__((always_inline)) __m256i eight_rows(__m256i sum, __m256i bare, __m256i signed_weights) {
#if defined(__AVXVNNI__)
    return _mm256_dpbusd_avx_epi32(sum, bare, signed_weights);
#else
    return _mm256_add_epi32(sum, _mm256_madd_epi16(_mm256_maddubs_epi16(bare, signed_weights), _mm256_set1_epi16(1)));
#endif
}
static inline __attribute__((always_inline)) void sixteen_by(const int count, const int8_t *w, const int8_t *v0, const int8_t *v1, const int8_t *v2, const int8_t *v3, int64_t quads, sixteen_t got) {
    const int8_t *v[4] = {v0, v1, v2, v3};
    __m256i a[4][2];
    for (int i = 0; i < 4; i++) a[i][0] = a[i][1] = _mm256_setzero_si256();
    for (int64_t q = 0; q < quads; q++, w += 64) {
        const __m256i w0 = _mm256_loadu_si256((const __m256i *)w), w1 = _mm256_loadu_si256((const __m256i *)(w + 32));
        for (int i = 0; i < count; i++) {
            int32_t four; memcpy(&four, v[i] + 4 * q, 4);
            const __m256i x = _mm256_set1_epi32(four), bare = _mm256_abs_epi8(x);
            a[i][0] = eight_rows(a[i][0], bare, _mm256_sign_epi8(w0, x));
            a[i][1] = eight_rows(a[i][1], bare, _mm256_sign_epi8(w1, x));
        }
    }
    for (int i = 0; i < 4; i++) { _mm256_storeu_si256((__m256i *)got[i], a[i][0]); _mm256_storeu_si256((__m256i *)(got[i] + 8), a[i][1]); }
}
#endif
/* As many positions as there are, up to four at a time. */
static void sixteen_by_some(int64_t count, const int8_t *w, const int8_t *const *v, int64_t quads, sixteen_t got) {
    switch (count) {
        case 1: sixteen_by(1, w, v[0], v[0], v[0], v[0], quads, got); break;
        case 2: sixteen_by(2, w, v[0], v[1], v[1], v[1], quads, got); break;
        case 3: sixteen_by(3, w, v[0], v[1], v[2], v[2], quads, got); break;
        default: sixteen_by(4, w, v[0], v[1], v[2], v[3], quads, got);
    }
}

/* One product, or two that take the same values (``p2``): their groups of 16 rows are one pile, the first's and
   then the second's, handed out together as the sums of a row at a time hand two products out. */
typedef struct { const product_t *p, *p2; const int8_t *v; const int32_t *steps; int64_t n, run; int64_t *out, *out2; int64_t step, step2; atomic_long *next; int64_t some; } sixteens_t;
static void sixteens_rows(void *given, int64_t part, int64_t parts) {
    const sixteens_t *u = given;
    const int64_t firsts = (u->p->outs + 15) / 16, all = firsts + (u->p2 ? (u->p2->outs + 15) / 16 : 0);
    const int64_t cols = u->p->cols, quads = cols / 4, n = u->n, run = u->run, runs = (cols + run - 1) / run;
    (void)part; (void)parts;
    for (int64_t first; (first = atomic_fetch_add(u->next, u->some)) < all; )
    for (int64_t taken = first; taken < first + u->some && taken < all; taken++) {
        const int second = taken >= firsts;
        const product_t *p = second ? u->p2 : u->p;
        int64_t *const out = second ? u->out2 : u->out;
        const int64_t step = second ? u->step2 : u->step, g = second ? taken - firsts : taken;
        const int64_t o0 = g * 16, rows = p->outs - o0 < 16 ? p->outs - o0 : 16;
        const int8_t *laid = (const int8_t *)p->laid + g * quads * 64;
        for (int64_t r = 0, lo = 0; lo < cols; r++, lo += run) {  /* a run of columns against every position: the 16 rows' weights of one run stay close by */
            const int64_t hi = lo + run < cols ? lo + run : cols;
            for (int64_t j = 0; j < n; j += 4) {
                const int8_t *v[4];
                for (int64_t i = 0; i < 4; i++) v[i] = u->v + (j + i < n ? j + i : n - 1) * cols + lo;
                sixteen_t got;
                sixteen_by_some(n - j < 4 ? n - j : 4, laid + lo / 4 * 64, v, (hi - lo) / 4, got);
                for (int64_t i = 0; i < 4 && j + i < n; i++) {
                    const int32_t by = u->steps[(j + i) * runs + r];
                    int64_t *mine = out + (j + i) * step + o0;
#ifndef DOT8
                    for (int64_t o = 0; o < rows; o++) mine[o] = (r ? mine[o] : 0) + (int64_t)got[i][o] * by;
#else
                    if (rows == 16) {
                        for (int64_t f = 0; f < 4; f++) {
                            const int64x2_t low = vmull_n_s32(vget_low_s32(got[4 * i + f]), by), high = vmull_high_n_s32(got[4 * i + f], by);
                            vst1q_s64(mine + 4 * f, r ? vaddq_s64(vld1q_s64(mine + 4 * f), low) : low);
                            vst1q_s64(mine + 4 * f + 2, r ? vaddq_s64(vld1q_s64(mine + 4 * f + 2), high) : high);
                        }
                    } else {  /* a last group of fewer rows: only those that there are */
                        int32_t plain[16];
                        for (int64_t f = 0; f < 4; f++) vst1q_s32(plain + 4 * f, got[4 * i + f]);
                        for (int64_t o = 0; o < rows; o++) mine[o] = (r ? mine[o] : 0) + (int64_t)plain[o] * by;
                    }
#endif
                }
            }
        }
        for (int64_t j = 0; j < n; j++) {  /* the bias, then the shift: SRSHL by a negative count rounds halves upward, as ``shift`` does */
            int64_t *mine = out + j * step + o0;
            int64_t o = 0;
#ifdef DOT8
            for (; o + 2 <= rows; o += 2) {
                const int64x2_t sum = p->bias ? vaddq_s64(vld1q_s64(mine + o), vld1q_s64(p->bias + o0 + o)) : vld1q_s64(mine + o);
                vst1q_s64(mine + o, vrshlq_s64(sum, vnegq_s64(vmovl_s32(vld1_s32(p->by + o0 + o)))));
            }
#endif
            for (; o < rows; o++) mine[o] = summed(mine[o], p->bias ? p->bias[o0 + o] : 0, p->by[o0 + o], no_limit());
        }
    }
}
/* One position's sums go to the threads for one position: as many as the machine's memory serves. */
static void sums_sixteens(const model_t *m, const product_t *p, const product_t *p2, const given_t *g) {
    const int64_t all = (p->outs + 15) / 16 + (p2 ? (p2->outs + 15) / 16 : 0);
    int64_t parts = g->n == 1 ? m->threads_one : m->threads;
    if (parts < 1) parts = 1;
    if (parts > all) parts = all;
    if ((p->outs + (p2 ? p2->outs : 0)) * p->cols * g->n < m->least) parts = 1;
    atomic_long next = 0;
    /* One position's sums wait for the weights to be read, not for a thread: there each thread keeps one run of
       groups, as the sums of a row at a time keep one run of rows (dealt out in small lots, a token takes longer). */
    sixteens_t u = {p, p2, g->high, g->steps, g->n, m->run, g->out, g->out2, g->step, g->step2, &next, g->n == 1 ? (all + parts - 1) / parts : TAKING(all, parts)};
    hand_out(m, parts, sixteens_rows, &u);
}
static int takes_sixteens(int64_t run) { return run > 0 && run % 4 == 0; }
#endif

/* -- the ways, and which one a product goes -------------------------------------------------------- */

/* This program's own sums, a row at a time: the way every product of few positions is done, and of many where
   the product names no other. */
static inline int with_offsets(const product_t *p) { return p && p->runs && p->runs->less; }
/* Weights in runs with offsets take, for each run of each position, the step times the sum of the run's values:
   the same for every row, so made once for a product. */
static void runs_offsets(const given_t *g, int64_t cols, int32_t *offs) {
    const int64_t groups = cols / RUNS_OF_VALUES;
    for (int64_t j = 0; j < g->n; j++)
        for (int64_t r = 0; r < groups; r++) {
            const int8_t *n = g->high + j * cols + r * RUNS_OF_VALUES;
            int32_t sum = 0;
            for (int i = 0; i < RUNS_OF_VALUES; i++) sum += n[i];
            offs[j * groups + r] = sum * g->steps[j * groups + r];
        }
}
static void sums_own(const model_t *m, const product_t *p, const product_t *p2, const given_t *g) {
    sums_t s = {p, p2, g->n, g->high, g->low, g->out, g->out2, g->step, g->step2, m->block, g->steps, m->run, m->dot8, m->pairs && (!p2 || p2->pair), step_most(m), 0};
    int64_t all = p->outs + (p2 ? p2->outs : 0);
    int parts = g->n == 1 ? m->threads_one : m->threads;
    const int64_t groups = p->cols / RUNS_OF_VALUES;
    int32_t few[1024], *offs = 0;
    if (with_offsets(p) || with_offsets(p2)) {
        offs = g->n * groups <= 1024 ? few : malloc(sizeof(int32_t) * (size_t)(g->n * groups));
        runs_offsets(g, p->cols, offs);
        s.offs = offs;
    }
    if (all * p->cols * g->n < m->least || parts < 2) { rows2(&s, 0, all); if (offs != few) free(offs); return; }  /* too small to be worth handing out */
    atomic_long next = 0;
    /* One position's sums wait for the weights to be read, not for a thread: there each thread keeps one run of rows
       (dealt out in small lots, a token took a fifth longer to write). An even number: rows go in pairs where they can. */
    rows_share_t share = {&s, all, ((g->n == 1 ? (all + parts - 1) / parts : TAKING(all, parts)) + 1) & ~(int64_t)1, &next};
    hand_out(m, parts, rows_share, &share);
    if (offs != few) free(offs);
}
static int takes_own(int64_t run) { (void)run; return 1; }
static int needs_own(const model_t *m) { return m->pairs ? PAIRED : 0; }

#ifdef UNIT8
/* -- the matrix unit for weights kept in runs ---------------------------------------------------------------
   Such weights are summed against values in runs of 32 columns, and every run of the weights has a scale of
   its own: a row's sum is, over the runs, the run's sum of small numbers against narrowed values, times the
   position's step for those columns, times the row's scale for the run (less, in a kind with offsets, the row's
   offset for the run times the step times the sum of the run's values). So a square is read out of the unit
   at the end of every run of weights, and what is read out is ended on the processor's own vectors: one
   multiplication by the step, one into 64 bits by the scale, for every row, position and run. With runs this
   short that ending is most of the work. (The 8-bit way above ends a run into each position's sums where they
   lie, far from one another: given values in runs of 32 columns it was slower than a row at a time.) Here a
   group of 64 rows has its weights unpacked and laid side by side once, in this thread's own memory, and goes
   against 128 positions at a time: for every 256 columns one stay in the unit reads out those positions' squares
   of every run, and they are ended into 128 x 64 sums that wait close by until the last column, where the bias
   and the shift end them into what the product gives.

   A run's sum of small numbers against values, times the step, fits 32 bits in every kind (128 * 127 * 32 * 259
   at most); a row's scale for a run (D * sc) does too, being what a weight multiplied out is made of.

   Where a run of weights is 16 columns, two squares are read out and ended for every run of values, and reading
   out what the unit has just written is what this way waits for most. So where the scales are small enough (as
   those of a file of 3-bit weights are, being 6-bit there), a group of rows has each run's scale multiplied into
   its small numbers as they are laid out: the unit then takes a whole run of values at a stay, half as much is
   read out and ended, and what is left of a row's scale is D alone. The sums are the same ones: sc is only
   taken before the columns are added up instead of after. */
#define RUNS_TOGETHER 256  /* columns whose runs' squares one stay in the unit reads out: a super-block of a kind, or as many columns of the kind whose runs are their own */
#define RUNS_LOTS 8        /* lots of 16 positions a group of rows goes against at a time (timed with 1, 2, 4 and 8: 4.35, 3.28, 3.26 and 3.08 s) */

/* Whether each of ``count`` scales is within low..high. */
static int scales_within(const int8_t *s, int64_t count, int low, int high) {
    const int8x16_t least = vdupq_n_s8((int8_t)low), most = vdupq_n_s8((int8_t)high);
    int64_t i = 0;
    for (; i + 16 <= count; i += 16) {
        const int8x16_t v = vld1q_s8(s + i);
        if (vmaxvq_u8(vorrq_u8(vcltq_s8(v, least), vcgtq_s8(v, most)))) return 0;
    }
    for (; i < count; i++) if (s[i] < low || s[i] > high) return 0;
    return 1;
}

/* Rows o0 up to o0 + 64 of weights kept in runs (``rows`` of them there are; the rest hold nothing), for the
   unit: ``w`` as its 8-bit sums take weights (four groups of 16 rows after one another, each for every 4 columns
   the 16 rows' 4 numbers side by side); for each run, the 64 rows' scales multiplied out (``by``: D * sc); and in
   a kind with offsets, for each run the 64 rows' offsets (``less``: m) and for each super-block the 64 rows'
   scales for those (``block_less``: Dm).

   In a kind that folds, where every scale of these rows is within -128 / folds .. 127 / folds, the scales go
   into the small numbers and 1 is given: ``w`` then holds -sc * q, and ``by`` for each run of values (two runs
   of weights) the 64 rows' -D. The sign is turned because sc * q is within -127 .. 128 (128 being the least
   scale times the least small number), which 8 bits hold the other way round. */
static int runs_laid(const runs_t *p, int64_t o0, int64_t rows, int64_t cols, int8_t *w, int32_t *by, int32_t *less, int32_t *block_less) {
    const int kind = p->kind, folds = runs_kinds[kind].folds;
    const int64_t wide = columns_a_block(kind), blocks = cols / wide, runs = runs_kinds[kind].runs, size = runs_kinds[kind].size, quads = cols / 4;
    const int folded = folds && scales_within(p->scale + o0 * blocks * runs, rows * blocks * runs, -128 / folds, 127 / folds);
    int8_t u[64][256];
    const int8_t *of[4][16];
    for (int64_t i = 0; i < 64; i++) of[i / 16][i % 16] = i < rows ? u[i] : 0;
    for (int64_t b = 0; b < blocks; b++) {
        for (int64_t i = 0; i < 64; i++) {
            const int64_t at = (o0 + i) * blocks + b;
            if (i < rows) unpack(kind, p->small + at * size, u[i]);
            const int64_t D = i < rows ? p->block_scale[at] : 0;
            if (folded) {
                for (int64_t r = 0; r < runs; r += 2) {  /* (a kind that folds has runs of 16: one of the processor's vectors each) */
                    if (i < rows) {
                        const int8_t *sc = p->scale + at * runs + r;
                        vst1q_s8(u[i] + r * 16, vmulq_s8(vld1q_s8(u[i] + r * 16), vdupq_n_s8((int8_t)-sc[0])));
                        vst1q_s8(u[i] + r * 16 + 16, vmulq_s8(vld1q_s8(u[i] + r * 16 + 16), vdupq_n_s8((int8_t)-sc[1])));
                    }
                    by[(b * runs + r) / 2 * 64 + i] = (int32_t)-D;
                }
                continue;
            }
            for (int64_t r = 0; r < runs; r++) {
                by[(b * runs + r) * 64 + i] = (int32_t)(D * (i < rows && p->scale ? p->scale[at * runs + r] : 1));
                if (less) less[(b * runs + r) * 64 + i] = i < rows ? p->less[at * runs + r] : 0;
            }
            if (less) block_less[b * 64 + i] = i < rows ? p->block_less[at] : 0;
        }
        for (int64_t t = 0; t < 4; t++) side_by_side(of[t], 0, wide / 4, w + (t * quads + b * (wide / 4)) * 64);
    }
    return folded;
}

/* One stay in the unit: for each of ``lots`` lots of 16 positions and each of ``runs`` runs of weights (``each``
   groups of 4 columns a run, the first run starting at the group ``first``), the square of the run for 64 rows,
   read out: ``got`` holds, a lot after another and in it a run after another, each position's 64 sums. Nothing
   but the unit's own instructions is in here (see ``unit8_squares``). ``apart``: how far apart the four groups
   of rows lie, and a lot's values from the next lot's. */
__arm_new("za") __arm_locally_streaming
static void unit_runs_squares(const int8_t *w0, const int8_t *x, int64_t apart, int64_t first, int64_t each, int64_t runs, int64_t lots, int32_t *got) {
    const svbool_t all8 = svptrue_b8(), all32 = svptrue_b32();
    const int8_t *w1 = w0 + apart, *w2 = w1 + apart, *w3 = w2 + apart;
    for (int64_t lot = 0; lot < lots; lot++, x += apart)
        for (int64_t r = 0; r < runs; r++) {
            int32_t *mine = got + (lot * runs + r) * 1024;
            svzero_za();
            for (int64_t q = first + r * each; q < first + (r + 1) * each; q++) {
                const svint8_t v = svld1_s8(all8, x + q * 64);
                svmopa_za32_s8_m(0, all8, all8, v, svld1_s8(all8, w0 + q * 64)); svmopa_za32_s8_m(1, all8, all8, v, svld1_s8(all8, w1 + q * 64));
                svmopa_za32_s8_m(2, all8, all8, v, svld1_s8(all8, w2 + q * 64)); svmopa_za32_s8_m(3, all8, all8, v, svld1_s8(all8, w3 + q * 64));
            }
            for (uint32_t i = 0; i < 16; i++) {
                svst1_hor_za32(0, i, all32, mine + i * 64); svst1_hor_za32(1, i, all32, mine + i * 64 + 16);
                svst1_hor_za32(2, i, all32, mine + i * 64 + 32); svst1_hor_za32(3, i, all32, mine + i * 64 + 48);
            }
        }
}

/* What a stay read out, ended into each position's 64 sums (``total``; ``first``: they start here). A run's sums
   of a position are multiplied by the position's step for the run's columns (``a_step`` runs of weights to a run
   of values: ``steps`` and ``offs`` are the position's from the first of these runs' columns on, ``groups`` to a
   position), then by each row's scale for the run into 64 bits. In a kind with offsets these runs are one
   super-block: each row's offsets times the position's sums for the runs' columns add up in 32 bits (as in
   ``runs_eights``) and are taken off at the end, times the row's scale for them.

   Sixteen rows at a time, each four with sums of their own: a sum waits for the multiplication before it, and
   one row of four at a time spent most of its time waiting. The lots are ended in the order they were read
   out, so the one the unit has only just written is read last (see ``unit8_rows``). */
static void unit_runs_ended(const int32_t *got, int64_t runs, int64_t a_step, const int32_t *steps, const int32_t *offs, int64_t groups,
                            const int32_t *by, const int32_t *less, const int32_t *block_less, int64_t here, int64_t *total, int first) {
    for (int64_t j = 0; j < here; j++) {
        const int32_t *mine = got + j / 16 * runs * 1024 + j % 16 * 64, *st = steps + j * groups, *of = offs ? offs + j * groups : 0;
        int64_t *to = total + j * 64;
        for (int64_t k = 0; k < 64; k += 16) {
            int64x2_t sum[8];
            int32x4_t taken[4];
            for (int f = 0; f < 8; f++) sum[f] = first ? vdupq_n_s64(0) : vld1q_s64(to + k + 2 * f);
            for (int f = 0; f < 4; f++) taken[f] = vdupq_n_s32(0);
            for (int64_t r = 0; r < runs; r++) {
                const int32x4_t step = vdupq_n_s32(st[r / a_step]);
                const int32_t *sums = mine + r * 1024 + k, *scales = by + r * 64 + k;
                for (int f = 0; f < 4; f++) {
                    const int32x4_t part = vmulq_s32(vld1q_s32(sums + 4 * f), step), scale = vld1q_s32(scales + 4 * f);
                    sum[2 * f] = vmlal_s32(sum[2 * f], vget_low_s32(part), vget_low_s32(scale));
                    sum[2 * f + 1] = vmlal_high_s32(sum[2 * f + 1], part, scale);
                }
                if (less) {
                    const int32x4_t off = vdupq_n_s32(of[r / a_step]);
                    for (int f = 0; f < 4; f++) taken[f] = vmlaq_s32(taken[f], vld1q_s32(less + r * 64 + k + 4 * f), off);
                }
            }
            if (less)
                for (int f = 0; f < 4; f++) {
                    const int32x4_t scale = vld1q_s32(block_less + k + 4 * f);
                    sum[2 * f] = vmlsl_s32(sum[2 * f], vget_low_s32(taken[f]), vget_low_s32(scale));
                    sum[2 * f + 1] = vmlsl_high_s32(sum[2 * f + 1], taken[f], scale);
                }
            for (int f = 0; f < 8; f++) vst1q_s64(to + k + 2 * f, sum[f]);
        }
    }
}

typedef struct { const product_t *p; const int8_t *laid; const int32_t *steps, *offs; int64_t n; int64_t *out; int64_t step; atomic_long *next; int64_t some; } unit_runs_t;

/* Built with RUNS_TIMED only to say where this way's time goes (``experiments/time_runs_ways.py --parts``): the
   seconds of all the threads together laying out a block's weights, in the unit's squares, ending the runs, and
   adding the bias and shifting; and the clock's seconds laying out the values before the threads start. */
#ifdef RUNS_TIMED
double runs_spent[5];
static pthread_mutex_t runs_spent_lock = PTHREAD_MUTEX_INITIALIZER;
#define RUNS_PART(slot, what) do { const double began_ = now(); what; mine[slot] += now() - began_; } while (0)
#else
#define RUNS_PART(slot, what) what
#endif

static void unit_runs_rows(void *given, int64_t part, int64_t parts) {
    const unit_runs_t *u = given;
    const product_t *p = u->p;
    const runs_t *kept = p->runs;
    const int64_t cols = p->cols, quads = cols / 4, groups = cols / RUNS_OF_VALUES, own = runs_kinds[kept->kind].run, blocks = (p->outs + 63) / 64;
    /* this thread's own: 64 rows' weights laid out, their scales and offsets, what a stay reads out, and the sums that wait
       (room for the kind's own runs: rows whose scales went into their small numbers have half as many) */
    int8_t *w = malloc((size_t)cols * 64);
    int32_t *by = malloc(sizeof(int32_t) * (size_t)(cols / own) * 64), *less = kept->less ? malloc(sizeof(int32_t) * (size_t)(cols / own) * 64) : 0;
    int32_t *block_less = kept->less ? malloc(sizeof(int32_t) * (size_t)(cols / RUNS_TOGETHER) * 64) : 0;  /* (a kind with offsets: a super-block is what a stay takes) */
    int32_t *got = malloc(sizeof(int32_t) * RUNS_LOTS * (size_t)(RUNS_TOGETHER / own) * 1024);
    int64_t *total = malloc(sizeof(int64_t) * RUNS_LOTS * 16 * 64);
#ifdef RUNS_TIMED
    double mine[4] = {0, 0, 0, 0};
#endif
    (void)part; (void)parts;
    for (int64_t first; (first = atomic_fetch_add(u->next, u->some)) < blocks; )  /* see TAKING */
        for (int64_t b = first; b < first + u->some && b < blocks; b++) {
            const int64_t o0 = b * 64, rows = o0 + 64 < p->outs ? 64 : p->outs - o0;
            int folded = 0;
            RUNS_PART(0, folded = runs_laid(kept, o0, rows, cols, w, by, less, block_less));
            const int64_t length = folded ? RUNS_OF_VALUES : own, a_step = RUNS_OF_VALUES / length, all = cols / length, most = RUNS_TOGETHER / length;
            for (int64_t j0 = 0; j0 < u->n; j0 += 16 * RUNS_LOTS) {
                const int64_t here = j0 + 16 * RUNS_LOTS < u->n ? 16 * RUNS_LOTS : u->n - j0;
                for (int64_t r0 = 0; r0 < all; r0 += most) {
                    const int64_t runs = r0 + most < all ? most : all - r0, g0 = r0 / a_step;
                    RUNS_PART(1, unit_runs_squares(w, u->laid + j0 / 16 * quads * 64, quads * 64, r0 * length / 4, length / 4, runs, (here + 15) / 16, got));
                    RUNS_PART(2, unit_runs_ended(got, runs, a_step, u->steps + j0 * groups + g0, u->offs ? u->offs + j0 * groups + g0 : 0, groups,
                                                 by + r0 * 64, less ? less + r0 * 64 : 0, less ? block_less + r0 / most * 64 : 0, here, total, r0 == 0));
                }
#ifdef RUNS_TIMED
                const double last = now();
#endif
                for (int64_t j = 0; j < here; j++) {  /* the bias, then the shift: SRSHL by a negative count rounds halves upward, as ``shift`` does */
                    const int64_t *sum = total + j * 64;
                    int64_t *to = u->out + (j0 + j) * u->step + o0;
                    int64_t k = 0;
                    for (; k + 2 <= rows; k += 2) {
                        const int64x2_t v = p->bias ? vaddq_s64(vld1q_s64(sum + k), vld1q_s64(p->bias + o0 + k)) : vld1q_s64(sum + k);
                        vst1q_s64(to + k, vrshlq_s64(v, vnegq_s64(vmovl_s32(vld1_s32(p->by + o0 + k)))));
                    }
                    for (; k < rows; k++) to[k] = finish8(p, o0 + k, sum[k]);
                }
#ifdef RUNS_TIMED
                mine[3] += now() - last;
#endif
            }
        }
#ifdef RUNS_TIMED
    pthread_mutex_lock(&runs_spent_lock);
    for (int i = 0; i < 4; i++) runs_spent[i] += mine[i];
    pthread_mutex_unlock(&runs_spent_lock);
#endif
    free(w); free(by); free(less); free(block_less); free(got); free(total);
}

static void product_unit_runs(const model_t *m, const product_t *p, const int8_t *laid, const int32_t *steps, const int32_t *offs, int64_t n, int64_t *out, int64_t step) {
    const int64_t blocks = (p->outs + 63) / 64;
    int64_t parts = m->threads < 1 ? 1 : m->threads;
    if (parts > blocks) parts = blocks;
    if (p->outs * p->cols * n < m->least) parts = 1;
    atomic_long next = 0;
    unit_runs_t u = {p, laid, steps, offs, n, out, step, &next, TAKING(blocks, parts)};  /* (the offsets' sums are read only for a product that has offsets) */
    hand_out(m, parts, unit_runs_rows, &u);
}
/* The values are laid out as for the unit's 8-bit sums, once for both products; so are the offsets' sums. */
static void sums_unit_runs(const model_t *m, const product_t *p, const product_t *p2, const given_t *g) {
    const int64_t groups = p->cols / RUNS_OF_VALUES;
    int8_t *laid = room_for(g->room, 0, (size_t)((g->n + 15) / 16) * (p->cols / 4) * 64);
    int32_t *offs = with_offsets(p) || with_offsets(p2) ? room_for(g->room, 1, sizeof(int32_t) * (size_t)(g->n * groups)) : 0;
#ifdef RUNS_TIMED
    const double laying = now();
#endif
    lay_unit8(m, g->high, g->n, p->cols, laid);
    if (offs) runs_offsets(g, p->cols, offs);
#ifdef RUNS_TIMED
    runs_spent[4] += now() - laying;
#endif
    product_unit_runs(m, p, laid, g->steps, offs, g->n, g->out, g->step);
    if (p2) product_unit_runs(m, p2, laid, g->steps, offs, g->n, g->out2, g->step2);
}
static int takes_unit_runs(int64_t run) { return run == RUNS_OF_VALUES && unit_lanes() == 8; }  /* such weights' values, and squares of 16 by 16 */
#endif

#ifdef EIGHTS
/* -- weights kept in runs, a run to a lane of a vector (x86) ------------------------------------

   The own sums of such weights take 32 columns into the eight lanes of a vector, four columns to a lane, and add
   lanes up into runs afterwards; and every position's values are given the weights' signs first, for the
   instruction takes one side without a sign. Here the columns are laid out beforehand so that a lane is a run:
   of the eight vectors that 256 columns take, each holds four columns of every run (where 32 columns are a run),
   or of every second run (where 16 are: four vectors for the runs of even number, four for those of odd, a
   step's two runs in the same lane of each). The instruction then adds straight into the runs' sums. A call's
   values are laid out so once; a row's 256 columns are, once for the positions they are summed against
   (``LANES_TOGETHER`` at a time), and stay in the processor's registers meanwhile.

   The weights go in without a sign by being counted from the least a small number of their kind can be (-4, -32
   or -128; the kinds from 0 up are so already). That adds to a run's sum the least times the sum of the run's
   values, which no row changes: it is made ready with the values, as the offsets' sums are, and a run's sum
   starts from it. The sums are the own sums' to the last bit: the same whole numbers, added in another order. */
#ifndef LANES_TOGETHER
#define LANES_TOGETHER 16  /* positions a row's columns are summed against once laid out: their values' 256 columns stay in the nearest cache */
#endif

/* 256 bytes that are 8 runs of 32, each with ``add`` added: vector i holds bytes 4i..4i+3 of every run, run r in lane r. */
static inline __attribute__((always_inline)) void lanes_of_32(const uint8_t *from, const __m256i add, __m256i *out) {
    __m256i r[8], t[8], u[8];
    for (int i = 0; i < 8; i++) r[i] = _mm256_add_epi8(LOAD(from + 32 * i), add);
    for (int i = 0; i < 4; i++) { t[2 * i] = _mm256_unpacklo_epi32(r[2 * i], r[2 * i + 1]); t[2 * i + 1] = _mm256_unpackhi_epi32(r[2 * i], r[2 * i + 1]); }
    for (int i = 0; i < 2; i++) {  /* runs 0..3, then 4..7: lanes 0..3 and 4..7 of each still apart */
        u[4 * i] = _mm256_unpacklo_epi64(t[4 * i], t[4 * i + 2]); u[4 * i + 1] = _mm256_unpackhi_epi64(t[4 * i], t[4 * i + 2]);
        u[4 * i + 2] = _mm256_unpacklo_epi64(t[4 * i + 1], t[4 * i + 3]); u[4 * i + 3] = _mm256_unpackhi_epi64(t[4 * i + 1], t[4 * i + 3]);
    }
    for (int i = 0; i < 4; i++) { out[i] = _mm256_permute2x128_si256(u[i], u[i + 4], 0x20); out[i + 4] = _mm256_permute2x128_si256(u[i], u[i + 4], 0x31); }
}
/* 256 bytes that are 16 runs of 16, each with ``add`` added: vector i of the first four holds bytes 4i..4i+3 of the
   runs of even number, run 2r in lane r; vector i of the last four those of the runs of odd number, run 2r + 1 in lane r. */
static inline __attribute__((always_inline)) void lanes_of_16(const uint8_t *from, const __m256i add, __m256i *out) {
    __m256i r[8], t[8], u[8];
    for (int i = 0; i < 8; i++) r[i] = _mm256_add_epi8(LOAD(from + 32 * i), add);  /* runs 2i and 2i + 1: a half each */
    for (int i = 0; i < 4; i++) { t[2 * i] = _mm256_unpacklo_epi32(r[2 * i], r[2 * i + 1]); t[2 * i + 1] = _mm256_unpackhi_epi32(r[2 * i], r[2 * i + 1]); }
    for (int i = 0; i < 2; i++) {
        u[4 * i] = _mm256_unpacklo_epi64(t[4 * i], t[4 * i + 2]); u[4 * i + 1] = _mm256_unpackhi_epi64(t[4 * i], t[4 * i + 2]);
        u[4 * i + 2] = _mm256_unpacklo_epi64(t[4 * i + 1], t[4 * i + 3]); u[4 * i + 3] = _mm256_unpackhi_epi64(t[4 * i + 1], t[4 * i + 3]);
    }
    for (int i = 0; i < 4; i++) { out[i] = _mm256_permute2x128_si256(u[i], u[i + 4], 0x20); out[i + 4] = _mm256_permute2x128_si256(u[i], u[i + 4], 0x31); }
}
/* Can a kind go this way here? A byte counted from -128 is up to 255, and two products of such a one are past the
   16 bits that a processor without the four-products instruction adds them in: that kind is left to the own sums there. */
static inline int lanes_take(int kind) {
#if defined(__AVXVNNI__)
    (void)kind; return 1;
#else
    return kind != 3;
#endif
}

/* A call's values laid out, and each run's sum of them with its sign turned (``under``: what a run's sum starts
   from, once multiplied by the least of the kind). Runs of 16: 16 sums to 256 columns, the even runs' eight and
   then the odd ones'. Runs of 32: 8 sums, and only whole stretches of 256 columns are laid out. */
typedef struct { const int8_t *v; int64_t n, cols; int sixteens; int8_t *laid; int32_t *under; atomic_long *next; } lanes_lay_t;
static void lanes_lay(void *given, int64_t part, int64_t parts) {
    const lanes_lay_t *l = given;
    const int64_t blocks = l->cols / 256, sums = l->sixteens ? l->cols / 16 : l->cols / 32;
    const __m256i nothing = _mm256_setzero_si256(), one = _mm256_set1_epi8(1);
    (void)part; (void)parts;
    for (int64_t j; (j = atomic_fetch_add(l->next, 1)) < l->n; )
        for (int64_t b = 0; b < blocks; b++) {
            const uint8_t *from = (const uint8_t *)l->v + j * l->cols + 256 * b;
            int8_t *to = l->laid + j * l->cols + 256 * b;
            __m256i w[8], first = nothing, second = nothing;
            if (l->sixteens) lanes_of_16(from, nothing, w); else lanes_of_32(from, nothing, w);
            for (int i = 0; i < 4; i++) {
                STORE(to + 32 * i, w[i]); STORE(to + 128 + 32 * i, w[i + 4]);
                first = eight_rows(first, one, w[i]); second = eight_rows(second, one, w[i + 4]);
            }
            if (l->sixteens) {
                STORE(l->under + j * sums + 16 * b, _mm256_sub_epi32(nothing, first));
                STORE(l->under + j * sums + 16 * b + 8, _mm256_sub_epi32(nothing, second));
            } else STORE(l->under + j * sums + 8 * b, _mm256_sub_epi32(nothing, _mm256_add_epi32(first, second)));
        }
}

/* Kinds 0 and 1: one row's sums against ``count`` positions, as ``runs_eights`` makes them. */
static inline __attribute__((always_inline)) void lanes_eights(const int kind, const runs_t *p, int64_t o, int64_t cols, const int8_t *laid, const int32_t *steps, const int32_t *offs,
                                                               int64_t count, int64_t *total) {
    const int64_t blocks = cols / 256, groups = cols / RUNS_OF_VALUES, size = runs_kinds[kind].size;
    const uint8_t *q = p->small + o * blocks * size, *m = p->less + o * blocks * 8;
    const int8_t *sc = p->scale + o * blocks * 8;
    const int32_t *D = p->block_scale + o * blocks, *Dm = p->block_less + o * blocks;
    for (int64_t k = 0; k < count; k++) total[k] = 0;
    for (int64_t b = 0; b < blocks; b++) {
        int8_t u[256];
        __m256i w[8];
        unpack(kind, q + b * size, u);
        lanes_of_32((const uint8_t *)u, _mm256_setzero_si256(), w);
        const __m256i scales = _mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(sc + 8 * b))), offsets = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(m + 8 * b)));
        for (int64_t k = 0; k < count; k++) {
            const int8_t *n = laid + k * cols + 256 * b;
            __m256i a = _mm256_setzero_si256(), c = _mm256_setzero_si256();
            for (int i = 0; i < 4; i++) { a = eight_rows(a, w[i], LOAD(n + 32 * i)); c = eight_rows(c, w[i + 4], LOAD(n + 128 + 32 * i)); }
            const int64_t sum = wide_products(_mm256_mullo_epi32(_mm256_add_epi32(a, c), scales), LOAD(steps + k * groups + 8 * b));
            const int32_t taken = eight_added(_mm256_mullo_epi32(offsets, LOAD(offs + k * groups + 8 * b)));
            total[k] += (int64_t)D[b] * sum - (int64_t)Dm[b] * taken;
        }
    }
}
/* Kinds 2 and 4: as ``runs_sixteens`` makes them. A step's two runs come in the same lane of two vectors, each
   times its scale and the two added: the eight steps' parts in their order. */
static inline __attribute__((always_inline)) void lanes_sixteens(const int kind, const runs_t *p, int64_t o, int64_t cols, const int8_t *laid, const int32_t *under, const int32_t *steps,
                                                                 int64_t count, int64_t *total) {
    const int64_t blocks = cols / 256, groups = cols / RUNS_OF_VALUES, size = runs_kinds[kind].size, sums = cols / 16;
    const uint8_t *q = p->small + o * blocks * size;
    const int8_t *sc = p->scale + o * blocks * 16;
    const int32_t *D = p->block_scale + o * blocks;
    const __m256i least = _mm256_set1_epi8(kind == 4 ? 4 : 32);  /* taken off a small number of -4 or -32 up: from 0 up */
    const __m128i times = _mm_cvtsi32_si128(kind == 4 ? 2 : 5);
    for (int64_t k = 0; k < count; k++) total[k] = 0;
    for (int64_t b = 0; b < blocks; b++) {
        int8_t u[256];
        __m256i w[8];
        unpack(kind, q + b * size, u);
        lanes_of_16((const uint8_t *)u, least, w);
        const __m256i both = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(sc + 16 * b)));  /* runs 2r and 2r + 1 in the two halves of lane r */
        const __m256i even = _mm256_srai_epi32(_mm256_slli_epi32(both, 16), 16), odd = _mm256_srai_epi32(both, 16);
        for (int64_t k = 0; k < count; k++) {
            const int8_t *n = laid + k * cols + 256 * b;
            const int32_t *from = under + k * sums + 16 * b;
            __m256i a = _mm256_sll_epi32(LOAD(from), times), c = _mm256_sll_epi32(LOAD(from + 8), times);
            for (int i = 0; i < 4; i++) { a = eight_rows(a, w[i], LOAD(n + 32 * i)); c = eight_rows(c, w[i + 4], LOAD(n + 128 + 32 * i)); }
            const __m256i parts = _mm256_add_epi32(_mm256_mullo_epi32(a, even), _mm256_mullo_epi32(c, odd));
            total[k] += (int64_t)D[b] * wide_products(parts, LOAD(steps + k * groups + 8 * b));
        }
    }
}
#if defined(__AVXVNNI__)
/* Kind 3: as ``runs_bytes`` makes them. A run's scale is its own, so each lane's part is taken into 64 bits where it
   stands, and a position's lanes are added up once, after the row's last run. Runs past the last whole 256 columns
   are summed against the values as they were given. */
static inline __attribute__((always_inline)) void lanes_bytes(const runs_t *p, int64_t o, int64_t cols, const int8_t *laid, const int32_t *under, const int8_t *v, const int32_t *steps,
                                                              int64_t count, int64_t *total) {
    const int64_t groups = cols / RUNS_OF_VALUES, blocks = groups / 8;
    const uint8_t *q = p->small + o * cols;
    const int32_t *D = p->block_scale + o * groups;
    __m256i wide[LANES_TOGETHER];
    for (int64_t k = 0; k < count; k++) wide[k] = _mm256_setzero_si256();
    for (int64_t b = 0; b < blocks; b++) {
        __m256i w[8];
        lanes_of_32(q + 256 * b, _mm256_set1_epi8((char)128), w);  /* a byte of -128 up, from 0 up */
        const __m256i by = LOAD(D + 8 * b), by_odd = _mm256_srli_epi64(by, 32);
        for (int64_t k = 0; k < count; k++) {
            const int8_t *n = laid + k * cols + 256 * b;
            __m256i a = _mm256_slli_epi32(LOAD(under + k * groups + 8 * b), 7), c = _mm256_setzero_si256();
            for (int i = 0; i < 4; i++) { a = eight_rows(a, w[i], LOAD(n + 32 * i)); c = eight_rows(c, w[i + 4], LOAD(n + 128 + 32 * i)); }
            const __m256i parts = _mm256_mullo_epi32(_mm256_add_epi32(a, c), LOAD(steps + k * groups + 8 * b));
            wide[k] = _mm256_add_epi64(wide[k], _mm256_add_epi64(_mm256_mul_epi32(parts, by), _mm256_mul_epi32(_mm256_srli_epi64(parts, 32), by_odd)));
        }
    }
    for (int64_t k = 0; k < count; k++) {
        const int8_t *n = v + k * cols;
        const int32_t *st = steps + k * groups;
        const __m128i two = _mm_add_epi64(_mm256_castsi256_si128(wide[k]), _mm256_extracti128_si256(wide[k], 1));
        int64_t rest = 0;
        for (int64_t g = 8 * blocks; g < groups; g++) {
            int32_t part = 0;
            for (int i = 0; i < 32; i++) part += (int32_t)(int8_t)q[32 * g + i] * (int32_t)n[32 * g + i];
            rest += (int64_t)(part * st[g]) * D[g];
        }
        total[k] = _mm_cvtsi128_si64(two) + _mm_extract_epi64(two, 1) + rest;
    }
}
#endif

typedef struct { const product_t *p; const int8_t *v, *laid; const int32_t *under, *steps, *offs; int64_t n; int64_t *out; int64_t step; atomic_long *next; int64_t some; } lanes_t;
/* Rows are a pile (see TAKING). The rows a thread has taken go against a few positions at a time: those positions'
   values stay near, and the rows' weights are read again for the next few. */
static void lanes_rows(void *given, int64_t part, int64_t parts) {
    const lanes_t *u = given;
    const product_t *p = u->p;
    const runs_t *kept = p->runs;
    const int64_t cols = p->cols, groups = cols / RUNS_OF_VALUES, sums = cols / runs_kinds[kept->kind].run;
    (void)part; (void)parts;
    for (int64_t first; (first = atomic_fetch_add(u->next, u->some)) < p->outs; ) {
        const int64_t last = first + u->some < p->outs ? first + u->some : p->outs;
        for (int64_t j = 0; j < u->n; j += LANES_TOGETHER) {
            const int64_t count = u->n - j < LANES_TOGETHER ? u->n - j : LANES_TOGETHER;
            const int8_t *laid = u->laid + j * cols;
            const int32_t *steps = u->steps + j * groups, *offs = u->offs ? u->offs + j * groups : 0, *under = u->under ? u->under + j * sums : 0;
            for (int64_t o = first; o < last; o++) {
                int64_t total[LANES_TOGETHER];
                if (kept->kind == 0) lanes_eights(0, kept, o, cols, laid, steps, offs, count, total);
                else if (kept->kind == 1) lanes_eights(1, kept, o, cols, laid, steps, offs, count, total);
                else if (kept->kind == 2) lanes_sixteens(2, kept, o, cols, laid, under, steps, count, total);
                else if (kept->kind == 4) lanes_sixteens(4, kept, o, cols, laid, under, steps, count, total);
#if defined(__AVXVNNI__)
                else lanes_bytes(kept, o, cols, laid, under, u->v + j * cols, steps, count, total);
#endif
                for (int64_t k = 0; k < count; k++) u->out[(j + k) * u->step + o] = finish8(p, o, total[k]);
            }
        }
    }
}
/* The values are laid out once for both products: twice where one's runs are of 16 columns and the other's of 32. */
static void sums_lanes(const model_t *m, const product_t *p, const product_t *p2, const given_t *g) {
    const product_t *both[2] = {p, p2};
    const int64_t cols = p->cols, groups = cols / RUNS_OF_VALUES, n = g->n;
    int needed[2] = {0, 0}, offsets = 0;  /* a layout for runs of 32 columns, one for runs of 16; the offsets' sums */
    for (int i = 0; i < 2; i++)
        if (both[i] && lanes_take(both[i]->runs->kind)) {
            needed[runs_kinds[both[i]->runs->kind].run == 16] = 1;
            offsets |= with_offsets(both[i]);
        }
    const size_t each[2] = {(size_t)(n * cols) + sizeof(int32_t) * (size_t)(n * (cols / 32)), (size_t)(n * cols) + sizeof(int32_t) * (size_t)(n * (cols / 16))};
    int8_t *room = needed[0] || needed[1] ? room_for(g->room, 0, (needed[0] ? each[0] : 0) + (needed[1] ? each[1] : 0)) : 0;
    int8_t *laid[2] = {room, room + (needed[0] ? each[0] : 0)};
    int32_t *offs = offsets ? room_for(g->room, 1, sizeof(int32_t) * (size_t)(n * groups)) : 0;
    const int64_t threads = n * cols < m->least / 16 || m->threads < 2 ? 1 : (m->threads < n ? m->threads : n);
    for (int sixteens = 0; sixteens < 2; sixteens++)
        if (needed[sixteens]) {
            atomic_long next = 0;
            lanes_lay_t l = {g->high, n, cols, sixteens, laid[sixteens], (int32_t *)(laid[sixteens] + n * cols), &next};
            hand_out(m, threads, lanes_lay, &l);
        }
    if (offs) runs_offsets(g, cols, offs);
    for (int i = 0; i < 2; i++) {
        const product_t *one = both[i];
        if (!one) continue;
        int64_t *out = i ? g->out2 : g->out;
        const int64_t step = i ? g->step2 : g->step;
        if (!lanes_take(one->runs->kind)) {  /* (this kind, on this processor: the own sums) */
            const given_t alone = {n, g->high, g->low, g->steps, out, step, 0, 0, g->room};
            sums_own(m, one, 0, &alone);
            continue;
        }
        const int sixteens = runs_kinds[one->runs->kind].run == 16;
        int64_t parts = n == 1 ? m->threads_one : m->threads;
        if (parts < 1 || one->outs * cols * n < m->least) parts = 1;
        if (parts > one->outs) parts = one->outs;
        atomic_long next = 0;
        /* (a kind from 0 up has nothing to start its runs' sums from, and only a kind with offsets reads their sums) */
        lanes_t u = {one, g->high, laid[sixteens], (const int32_t *)(laid[sixteens] + n * cols), g->steps, offs, n, out, step, &next, parts > 1 ? TAKING(one->outs, parts) : one->outs};
        hand_out(m, parts, lanes_rows, &u);
    }
}
static int takes_lanes(int64_t run) { return run == RUNS_OF_VALUES; }  /* such weights' values */
#endif

static const way_t ways[] = {
    {"own", takes_own, needs_own, sums_own},
#if defined(DOT8) || defined(EIGHTS)
    {"sixteens, 8-bit", takes_sixteens, 0, sums_sixteens},
#endif
#ifdef UNIT8
    {"unit, 8-bit", takes_unit8, 0, sums_unit8},
    {"unit, in runs", takes_unit_runs, 0, sums_unit_runs, 1},  /* of products whose weights are kept in runs, and of no others */
#endif
#ifdef EIGHTS
    {"lanes, in runs", takes_lanes, 0, sums_lanes},  /* of products whose weights are kept in runs, and of no others */
#endif
};
#define WAYS ((int64_t)(sizeof(ways) / sizeof(ways[0])))

/* For whoever loads a model: the ways this build has, by number (0 past the last), a way's name, and whether it
   can be used on this processor for values in runs of ``run`` columns. */
const way_t *way_at(int64_t number) { return number >= 0 && number < WAYS ? &ways[number] : 0; }
const char *way_name(const way_t *way) { return way->name; }
int way_takes(const way_t *way, int64_t run) { return way->takes(run); }
/* How many bits the matrix unit's vectors hold on this processor; 0 where this build has no way through one. */
#ifdef UNIT8
int64_t matrix_unit_bits(void) { return 64 * unit_lanes(); }
#else
int64_t matrix_unit_bits(void) { return 0; }
#endif

static inline int folds(const product_t *p) { return p && p->runs && runs_kinds[p->runs->kind].folds; }
/* (Weights whose scales go into their small numbers are read out of the unit half as often, and so pay the laying
   out of a group of rows back in fewer positions. Timed on an M4 Pro, one thread, 3-bit weights of 512 x 2048 and
   2048 x 512 against the own sums: level at 8 positions, 1.2 times as fast at 10, 1.3 at 12, 1.5 to 1.7 at 16,
   1.8 to 2 at 24; 4-bit weights, which do not fold, are level at 16 to 20.) */
static inline const way_t *way_of(const model_t *m, const product_t *p, const product_t *p2, int64_t n) {
    if (!p->many || (p2 && p2->many != p->many)) return &ways[0];
    if (n >= m->from || (p->many->sooner && 2 * n >= m->from && (folds(p) || folds(p2)))) return p->many;
    return m->below && n >= m->from_below ? m->below : &ways[0];
}
/* What has to be prepared of each position's values for this product (or these two) in a call of n positions. */
static inline int needs_of(const model_t *m, const product_t *p, const product_t *p2, int64_t n) {
    const way_t *way = way_of(m, p, p2, n);
    return way->needs ? way->needs(m) : 0;
}

/* The sums of ``g->n`` positions' values against the rows of one product, or of two that take the same values. */
static void product2(const model_t *m, const product_t *p, const product_t *p2, const given_t *g) {
    const way_t *way = way_of(m, p, p2, g->n);
    if (m->done) m->done[way - ways]++;
    way->sums(m, p, p2, g);
}

/* -- the steps ---------------------------------------------------------------------------------- */

/* ``floor``, if given: a number that stands under the root beside the row's squares, and its root rounded up,
   which counts as part of the row for how far the row is brought down (the small number a model adds under the
   root of a normalisation, where the row can be small enough for it to matter). */
static void norm(const int32_t *h, int64_t width, const int32_t *gain, int bare, int by, int16_t *out, const int64_t *floor) {
    int64_t largest = 0, t = 0;
    int64_t i = 0;
#ifdef NEON
    uint32x4_t most = vdupq_n_u32(0);
    for (; i + 4 <= width; i += 4) most = vmaxq_u32(most, vreinterpretq_u32_s32(vabsq_s32(vld1q_s32(h + i))));  /* the size of the least 32-bit number is 2^31, which fits unsigned */
    largest = vmaxvq_u32(most);
#endif
    for (; i < width; i++) { int64_t v = h[i] < 0 ? -(int64_t)h[i] : h[i]; if (v > largest) largest = v; }
    if (floor && largest < floor[1]) largest = floor[1];
    const int a = (int)down_to_14_bits(largest);
    i = 0;
#ifdef NEON
    /* squares of 32-bit numbers go into 64-bit lanes as they are; a lane takes 2^63 of them, and a row of 2^22
       numbers of 2^31 squared stays under that */
    if (width < ((int64_t)1 << 22)) {
        const int32x4_t down = vdupq_n_s32(-a);
        int64x2_t s0 = vdupq_n_s64(0), s1 = s0;
        for (; i + 4 <= width; i += 4) {
            const int32x4_t v = vshlq_s32(vld1q_s32(h + i), down);
            s0 = vmlal_s32(s0, vget_low_s32(v), vget_low_s32(v)); s1 = vmlal_high_s32(s1, v, v);
        }
        t = vaddvq_s64(vaddq_s64(s0, s1));
    }
#endif
    for (; i < width; i++) { int64_t v = h[i] >> a; t += v * v; }
    if (floor) t += floor[0] >> (2 * a);
    const int j = (int)up_to_22_bits(t);
    const int64_t q = over_root(t, j);
    const int first = 17 - j + a - bare;
    i = 0;
#ifdef NEON
    /* The same three steps in 64-bit lanes, two numbers to a lane pair. h * q is below 2^44; shifted left by less
       than 16 it stays in the lane, and so does a number within TOP times a 32-bit gain. Cutting off at TOP goes
       through 32 bits: a number too large for 32 bits stops at their limit on its own side first. */
    if (first > -16 && first < 64 && by > -16 && by < 64) {
        const int64x2_t first_back = vdupq_n_s64(-first), by_back = vdupq_n_s64(-by);
        const int32x4_t tops = vdupq_n_s32(TOP), bottoms = vdupq_n_s32(-TOP);
        const int32x2_t qs = vdup_n_s32((int32_t)q);
        for (; i + 4 <= width; i += 4) {
            const int32x4_t mine = vld1q_s32(h + i), gains = vld1q_s32(gain + i);
            const int64x2_t z0 = vshrq_n_s64(vmull_s32(vget_low_s32(mine), qs), 12), z1 = vshrq_n_s64(vmull_s32(vget_high_s32(mine), qs), 12);
            int32x4_t unit = vcombine_s32(vqmovn_s64(vrshlq_s64(z0, first_back)), vqmovn_s64(vrshlq_s64(z1, first_back)));
            unit = vmaxq_s32(vminq_s32(unit, tops), bottoms);
            const int64x2_t g0 = vrshlq_s64(vmull_s32(vget_low_s32(unit), vget_low_s32(gains)), by_back), g1 = vrshlq_s64(vmull_high_s32(unit, gains), by_back);
            const int32x4_t last = vmaxq_s32(vminq_s32(vcombine_s32(vqmovn_s64(g0), vqmovn_s64(g1)), tops), bottoms);
            vst1_s16(out + i, vmovn_s32(last));
        }
    }
#endif
    for (; i < width; i++) {
        int64_t z = ((int64_t)h[i] * q) >> 12;
        int64_t unit = clamp(shift(z, first), TOP);
        out[i] = (int16_t)clamp(shift(unit * gain[i], by), TOP);
    }
}
/* A reading of the stream: a position's row over the root of its squares, every column by its gain, onto the
   16-bit grid the step after reads. ``each``: the shift after the gain, a column its own (0: ``by`` for all).
   ``floor``: what stands under the root, and its root (0, 0: nothing). As the model's file says it: the row on a
   grid of its own between the root and the gains (``bare``), or multiplied as the division leaves it and
   rounded once; of 24 bits or 32. */
typedef struct { const int32_t *gain, *each; int32_t bare, by; const int64_t *floor; } read_t;
/* What a row of the stream is divided by: 12 bits of its root's reciprocal (``q``), the row over its root being
   row * q / 2^(29 - j + a). */
typedef struct { int64_t q; int a, j; } rooted_t;
static inline rooted_t rooted(const model_t *m, const int32_t *h, int64_t width, const int64_t *floor) {
    int64_t largest = 0, t = 0;
    for (int64_t i = 0; i < width; i++) { const int64_t v = h[i] < 0 ? -(int64_t)h[i] : h[i]; if (v > largest) largest = v; }
    if (floor && largest < floor[1]) largest = floor[1];
    const int a = (int)(m->wide_rows ? down_to_14_bits_of_32(largest) : down_to_14_bits(largest));
    for (int64_t i = 0; i < width; i++) { const int64_t v = (int64_t)h[i] >> a; t += v * v; }
    if (floor) t += floor[0] >> (2 * a);
    const int j = (int)up_to_22_bits(t);
    return (rooted_t){over_root(t, j), a, j};  /* (12 bits: times a 32-bit number and a 12-bit gain it stays within 64) */
}
static void reading(const model_t *m, const int32_t *h, int64_t width, read_t r, int16_t *out) {
    const int64_t *floor = r.floor[0] || r.floor[1] ? r.floor : 0;
    if (!m->as_left && !m->wide_rows && !r.each) { norm(h, width, r.gain, r.bare, r.by, out, floor); return; }
    const rooted_t u = rooted(m, h, width, floor);
    for (int64_t i = 0; i < width; i++) {
        const int64_t by = r.each ? r.each[i] : r.by;
        if (m->as_left) out[i] = (int16_t)onto((int64_t)h[i] * u.q * r.gain[i], 29 - u.j + u.a + by, TOP);
        else out[i] = (int16_t)clamp(shift(clamp(shift(((int64_t)h[i] * u.q) >> 12, 17 - u.j + u.a - r.bare), TOP) * r.gain[i], by), TOP);
    }
}
/* What a router beside a dense step reads of the stream: the row over its root, each column by its gain as the
   division leaves it, rounded once and cut off at ASKED_MOST. (Such a model's rows go to their gains so.) */
static void reading_asked(const model_t *m, const int32_t *h, int64_t width, const beside_t *b, int32_t *out) {
    const rooted_t u = rooted(m, h, width, b->floor_asked[0] || b->floor_asked[1] ? b->floor_asked : 0);
    for (int64_t i = 0; i < width; i++) out[i] = (int32_t)onto((int64_t)h[i] * u.q * b->gain_asked[i], 29 - u.j + u.a + b->each_asked[i], ASKED_MOST);
}
/* Every expert's score for a position, as the sums leave it (cut off at TOP by whoever reads it): what the router
   read against each of its rows, in 64 bits, exactly, and each row's shift. (A product is under 2^32, a reading
   being under 2^25 and a weight 8 bits: no width a model has brings the sum near 64 bits.) */
static void routed(const beside_t *b, const int32_t *asked, int64_t width, int64_t *scores) {
    for (int64_t e = 0; e < b->count; e++) {
        const int8_t *row = b->route + e * width;
        int64_t total = 0;
        for (int64_t i = 0; i < width; i++) total += (int64_t)asked[i] * row[i];
        scores[e] = shift(total, b->by_route[e]);
    }
}
/* The two on their own, for setting them against the reference's with values no text brings. */
void asked_alone(const model_t *m, int64_t layer, const int32_t *h, int32_t *out) { reading_asked(m, h, m->width, m->layer[layer].beside, out); }
void routed_alone(const model_t *m, int64_t layer, const int32_t *asked, int64_t *scores) { routed(m->layer[layer].beside, asked, m->width, scores); }
static inline read_t read_attn(const layer_t *y) { return (read_t){y->gain_attn, y->each_attn, y->bare_attn, y->by_attn, y->floor_attn}; }
static inline read_t read_mlp(const layer_t *y) { return (read_t){y->gain_mlp, y->each_mlp, y->bare_mlp, y->by_mlp, y->floor_mlp}; }
static inline read_t read_last(const model_t *m) { return (read_t){m->gain_last, m->each_last, m->bare_last, m->by_last, m->floor_last}; }
/* One of a model's readings on its own (0: before a layer's attention, 1: before its feed-forward step, 2: before the scores), for setting it against the reference's. */
void reading_alone(const model_t *m, int64_t layer, int which, const int32_t *h, int16_t *out) {
    reading(m, h, m->width, which == 2 ? read_last(m) : (which ? read_mlp(&m->layer[layer]) : read_attn(&m->layer[layer])), out);
}
void norm_alone(const int32_t *h, int64_t width, const int32_t *gain, int bare, int by, int16_t *out) { norm(h, width, gain, bare, by, out, 0); }
void norm_under_alone(const int32_t *h, int64_t width, const int32_t *gain, int bare, int by, int16_t *out, const int64_t *floor) { norm(h, width, gain, bare, by, out, floor); }  /* for setting it against the reference's */

/* A row brought to length one and multiplied by a gain, column by column: a head's query or key in the layers
   that normalise those. ``row``: numbers within TOP either way; they may all be small, so the row is doubled
   before its root is taken (the stream's rows, in ``norm``, never are). ``by``: the shift after the gain. */
#define UNIT 15  /* a row of length one is kept to 2^-15 */
/* What brings a row's numbers to length one: each is multiplied by ``by`` (the doubling, and 2^22 over the root),
   12 bits are dropped, and it is shifted by ``first`` onto 2^-UNIT. ``wide``: the row's numbers have up to 32
   bits (else 24). ``floor``, if given: a number that stands under the root beside the row's squares, and its
   root rounded up, which counts as part of the row for how far the row is doubled or brought down: a row far
   smaller than that root is divided by it alone. */
typedef struct { int64_t by; int first; } unit_t;
static unit_t to_length_one(const int64_t *row, int64_t n, const int64_t *floor, int wide) {
    int64_t largest = 0, t = 0;
    for (int64_t i = 0; i < n; i++) { const int64_t v = row[i] < 0 ? -row[i] : row[i]; if (v > largest) largest = v; }
    if (floor && largest < floor[1]) largest = floor[1];
    const int doubled = (int)doubled_to_14_bits(largest);
    const int64_t up = (int64_t)1 << doubled;
    const int a = (int)(wide ? down_to_14_bits_of_32(largest * up) : down_to_14_bits(largest * up));
    for (int64_t i = 0; i < n; i++) { const int64_t v = (row[i] * up) >> a; t += v * v; }
    if (floor) t += (floor[0] << (2 * doubled)) >> (2 * a);
    const int j = (int)up_to_22_bits(t);
    return (unit_t){up * over_root(t, j), 17 - j + a - UNIT};
}
static inline int64_t of_length_one(unit_t u, int64_t number) { return clamp(shift((number * u.by) >> 12, u.first), TOP); }
static inline void length_one_of(const int64_t *row, int64_t n, const int32_t *gain, int by, int wide, int16_t *out) {
    const unit_t u = to_length_one(row, n, 0, wide);
    for (int64_t i = 0; i < n; i++) out[i] = (int16_t)clamp(shift(of_length_one(u, row[i]) * gain[i], by), TOP);
}
static void length_one(const int64_t *row, int64_t n, const int32_t *gain, int by, int16_t *out) { length_one_of(row, n, gain, by, 0, out); }
void length_one_alone(const int64_t *row, int64_t n, const int32_t *gain, int by, int16_t *out) { length_one(row, n, gain, by, out); }  /* for setting it against the reference's */
/* A row over the root of its squares and ``floor``, each number by its gain (``gain`` 0: by none), as the division
   leaves it, rounded once: onto the grid ``by`` bits past the row's own (and for each column ``each`` more, if
   given), cut off at ``most``. No grid stands between the root and the gain. ``out`` may be the row. */
static void once_over_root(const int64_t *row, int64_t n, const int64_t *floor, int wide, const int32_t *gain, const int32_t *each, int64_t by, int64_t most,
                           int64_t *out) {
    const unit_t u = to_length_one(row, n, floor, wide);
    const int64_t own = u.first + UNIT + 12 + by;  /* (the row over its root is row * u.by / 2^(u.first + UNIT + 12)) */
    for (int64_t i = 0; i < n; i++) out[i] = onto(row[i] * u.by * (gain ? gain[i] : 1), own + (each ? each[i] : 0), most);
}
void once_over_root_alone(const int64_t *row, int64_t n, const int64_t *floor, int wide, const int32_t *gain, const int32_t *each, int64_t by, int64_t most,
                          int64_t *out) {  /* for setting it against the reference's */
    once_over_root(row, n, floor, wide, gain, each, by, most, out);
}
/* What a step made (``made``: its last product's sums), onto a position's stream brought to the grid after the
   step: as it is, or normalised first where the layer does that (``gain``; see ``layer_t``). */
static inline void joins(const model_t *m, int32_t *h, int64_t *made, int64_t width, int64_t by_stream, const int32_t *gain, const int32_t *each, const int64_t *floor) {
    if (gain) {
        for (int64_t i = 0; i < width; i++) made[i] = clamp(made[i], WRITTEN);
        once_over_root(made, width, floor, 1, gain, each, 0, m->most, made);
    }
    for (int64_t i = 0; i < width; i++) h[i] = (int32_t)clamp(shift(h[i], by_stream) + made[i], m->most);
}
/* The same without gains, with what a layer that keeps a matrix has besides (see ``to_length_one``). */
void to_length_one_alone(const int64_t *row, int64_t n, const int64_t *floor, int wide, int16_t *out) {
    const unit_t u = to_length_one(row, n, floor, wide);
    for (int64_t i = 0; i < n; i++) out[i] = (int16_t)of_length_one(u, row[i]);
}

/* ``x``: numbers within TOP either way (the caller cuts them off). */
static void turn_of(const layer_t *y, const int64_t *x, int64_t heads, int64_t head, int64_t position, int16_t *out) {
    const int64_t half = y->turned / 2;  /* the first ``turned`` columns of a head are turned; the rest pass as they are */
    const int16_t *cos = y->cos + position * half, *sin = y->sin + position * half;
    for (int64_t hd = 0; hd < heads; hd++) {
        const int64_t *v = x + hd * head;
        int16_t *to = out + hd * head;
        int64_t i = 0;
#ifdef NEON
        /* a value within TOP times a cosine or a sine (2^14 at most) is below 2^29, and two of them below 2^30:
           32-bit lanes; the shift by 14 rounds halves upward, as ``shift`` does */
        const int32x4_t tops = vdupq_n_s32(TOP), bottoms = vdupq_n_s32(-TOP);
        for (; i + 4 <= half; i += 4) {
            const int32x4_t a = vcombine_s32(vmovn_s64(vld1q_s64(v + i)), vmovn_s64(vld1q_s64(v + i + 2)));
            const int32x4_t b = vcombine_s32(vmovn_s64(vld1q_s64(v + half + i)), vmovn_s64(vld1q_s64(v + half + i + 2)));
            const int32x4_t c = vmovl_s16(vld1_s16(cos + i)), d = vmovl_s16(vld1_s16(sin + i));
            const int32x4_t first = vrshrq_n_s32(vmlsq_s32(vmulq_s32(a, c), b, d), 14), second = vrshrq_n_s32(vmlaq_s32(vmulq_s32(b, c), a, d), 14);
            vst1_s16(to + i, vmovn_s32(vmaxq_s32(vminq_s32(first, tops), bottoms)));
            vst1_s16(to + half + i, vmovn_s32(vmaxq_s32(vminq_s32(second, tops), bottoms)));
        }
#endif
        for (; i < half; i++) {
            to[i] = (int16_t)clamp(shift(v[i] * cos[i] - v[i + half] * sin[i], 14), TOP);
            to[half + i] = (int16_t)clamp(shift(v[i + half] * cos[i] + v[i] * sin[i], 14), TOP);
        }
        for (i = 2 * half; i < head; i++) to[i] = (int16_t)v[i];
    }
}
static void turn(const layer_t *y, const int64_t *x, int64_t heads, int64_t position, int16_t *out) { turn_of(y, x, heads, y->head, position, out); }
void turn_alone(const model_t *m, int64_t layer, const int64_t *x, int64_t heads, int64_t position, int16_t *out) { turn(&m->layer[layer], x, heads, position, out); }  /* for setting it against the reference's */

/* -- many positions at once ---------------------------------------------------------------------- */

/* What a layer's steps work on. Every array holds one run of numbers per position, back to back. */
typedef struct {
    const model_t *m; state_t *s; const layer_t *y;
    int64_t l, n, at0, from;
    state_t **each;                      /* if given: position j is of the job whose memory is each[j], at where[j] in it (a pass that
                                            several jobs share, a position of each); else all are of ``s``, from ``at0`` on */
    const int64_t *where;
    int64_t l0;                             /* the first layer of the part being read: the job's memory starts with that layer's */
    int64_t slot;                           /* which of the part's layers of its sort this one is (those that look back, those that keep a matrix): where the job's memory has it */
    int32_t *h;                          /* n x the stream's width (``stream_width``): the stream */
    int16_t *x, *q, *mixed, *inner;      /* n x width, n x the heads' widths together (twice), n x the gate's outs */
    int32_t *halved;                     /* n: how many times a position's inner values were halved onto its own grid (``curve_of``) */
    int16_t *let;                        /* n x the heads' widths together: a layer with a gate, what each number of what attention gives is let through by
                                            (a layer that keeps a matrix: n x its values, the gate's sums) */
    /* a layer that keeps a matrix: */
    int16_t *entering;                   /* n x (queries, keys, values): what a position's were summed to, before the positions before it join them */
    int16_t *unit_q, *unit_k;            /* n x the keys' widths together: each head's query and key, of length one */
    int32_t *value, *written;            /* n x the values; n x value heads: how much each head writes, of 2^16 */
    int64_t *keeps;                      /* n x value heads: how much of its matrix each head keeps, of 2^31 */
    int64_t noted, note_at;              /* numbers noted for a position in the whole model, and of them before this layer's */
    int8_t *high, *low;                  /* the values going into the next product, narrowed: as they are, and in pairs of positions */
    int32_t *steps;                      /* with 8-bit values: what each run of each position was divided by */
    int64_t *big, *more, *third;         /* sums coming out of products; position j's start at j * widest (third: j * kept) */
    int64_t widest, kept;                /* (kept: the most numbers any layer of the pass keeps of a position's keys) */
    /* a layer that keeps its last positions only, in a pass of more positions than it has rows to spare (``kept_ready``): */
    int16_t *apart_keys, *apart_values;  /* its keys and values from position ``apart_from`` on, a row each, until it has looked (0: in the job's memory) */
    int64_t apart_from, apart_rows;
    int16_t *lent;                       /* ... which lie in this, taken once for the pass */
    size_t lent_size;
    int64_t *seen;
    room_t *room;                        /* what the ways of doing products keep between one product and the next */
    int needs;                           /* what the product this step prepares values for wants besides the narrowing */
    atomic_long *next; int64_t some;        /* the next position no thread has taken in this step, and how many are taken at a time */
    int finish;                          /* looking back: a position's heads are taken together, and whoever takes them does what comes after for it */
    int64_t threads;                     /* how many threads its steps are handed out to: as many as its products are (0: as a pass of several positions) */
    const int64_t *sums; int32_t *scores; int64_t *best;  /* at the end: each position's sums against the table, where its scores go (or 0), and its best token */
    int64_t *made;                       /* a mixture: (n x chosen) x width, what each chosen expert made of each position, times what it counts for */
    /* a dense step beside a mixture: */
    int32_t *asked;                      /* n x width: what the router reads of the stream */
    int16_t *read;                       /* n x width: what the experts read of it */
    int64_t *dense;                      /* n x width: what the dense step made, normalised, until the experts' is added to it */
    int64_t chosen;                      /* and how many experts a position of this layer went through */
    struct expert_room *expert_room;     /* what an expert's products work in */
    /* a model that keeps several streams to a position: */
    int16_t *normed;                     /* n x (streams x width): each stream brought to length one, with its gains */
    int32_t *back;                       /* n x streams: how much of what the step being done makes goes back to each stream, of 2^15 */
    const mixing_t *mx;                  /* the place they are being mixed at */
    int64_t mixed_from;                  /* ... from this position of the pass on (the j-th being mixed is mixed_from + j) */
    int64_t noted_x;                     /* ... and where in a position's notes what the step reads goes; -1: nowhere */
    /* a model that reads a table by its tokens, in the pass that has that layer: */
    const int16_t *rows;                 /* n x the table's width: what each position reads */
    int16_t *added, *again;              /* n x the stream's width: what is added to each stream, and that brought to length one again */
    /* a model whose attention looks only at chosen positions: */
    int16_t *small_q;                    /* n x (small queries x small width): each position's, of length one, with gains, turned */
    int32_t *looks;                      /* n x (budget + group): the positions each position looks at, where that is not every one so far */
    int64_t *looking;                    /* n: how many those are; -1: every position so far */
    int choosing;                        /* the layer being done chooses (what ``looking`` says is this layer's) */
    back_t *save;                        /* where what the pass's last positions bring to what stands only as it is is kept (0: nowhere) */
    int64_t save_from, save_looking;     /* ... from which of the pass's positions on, and how many of the part's layers look back */
} pass_t;

/* The positions of a step, for whichever thread asks: see TAKING. */
#define POSITIONS(c, j) \
    for (int64_t from_; (from_ = atomic_fetch_add((c)->next, (c)->some)) < (c)->n; ) \
        for (int64_t j = from_; j < from_ + (c)->some && j < (c)->n; j++)

/* Whose position j is, and where in that job's text. */
static inline state_t *whose(const pass_t *c, int64_t j) { return c->each ? c->each[j] : c->s; }
static inline int64_t place_of(const pass_t *c, int64_t j) { return c->each ? c->where[j] : c->at0 + j; }
/* Where a layer's keys and values of a job's positions lie: a position's in the row its own number, counted from
   ``from``, leaves when divided by ``rows`` (every position's in its own row where there are that many rows). */
typedef struct { int16_t *keys, *values; int64_t rows, from; } kept_t;
static inline kept_t kept_of(const pass_t *c, const state_t *s) {
    if (c->apart_keys) return (kept_t){c->apart_keys, c->apart_values, c->apart_rows, c->apart_from};
    return (kept_t){keys_of(s, c->slot), values_of(s, c->slot), s->rows[c->slot], 0};
}
static inline int64_t row_of(const kept_t *k, int64_t at) { return (at - k->from) % k->rows; }

typedef void (*part_fn)(const pass_t *, int64_t part, int64_t parts);

/* A step that every position takes on its own, spread over threads. */
typedef struct { const pass_t *c; part_fn step; } position_share_t;
static void position_share(void *given, int64_t part, int64_t parts) {
    const position_share_t *g = given;
    g->step(g->c, part, parts);
}
/* ``units`` of a step, taken ``together`` at a time or a multiple of it (so that what belongs together goes to one thread). */
static void each_unit(pass_t *c, int64_t units, int64_t together, int64_t work, part_fn step) {
    const int64_t groups = units / together;
    const int64_t threads = c->threads ? c->threads : c->m->threads;
    int64_t parts = threads < groups ? threads : groups;
    const int alone = work < c->m->least || parts < 2;
    atomic_store(c->next, 0);
    c->some = alone ? units : together * TAKING(groups, parts);
    if (alone) { step(c, 0, 1); return; }
    position_share_t share = {c, step};
    hand_out(c->m, parts, position_share, &share);
}
/* A step that every position takes on its own: handed out whenever there are two positions or more. What such a
   step costs a position (a norm, a narrowing, the curve) is tens of times what handing it out costs, on every
   processor it was timed on, and whether it is "worth it" was once estimated here and estimated ten times too
   low: passes of 4 to 16 positions ran these steps on one thread. */
static void each_position(pass_t *c, int64_t count, part_fn step) { each_unit(c, count, 1, INT64_MAX, step); }

/* The largest inner size of a layer's feed-forward step: its gate's rows; in a mixture an expert's, or the shared expert's. */
static inline int64_t inner_of(const layer_t *y) {
    if (y->beside) return y->gate.outs > y->beside->experts[0].outs ? y->gate.outs : y->beside->experts[0].outs;
    if (!y->mixture) return y->gate.outs;
    const int64_t each = y->mixture->experts[0].outs, shared = y->mixture->shared ? y->mixture->shared[0].outs : 0;
    return each > shared ? each : shared;
}
/* How many experts a position of a layer goes through, the shared one with them. */
static inline int64_t through(const mixture_t *x) { return x->chosen + (x->shared != 0); }
/* What is noted for a position in a layer, in this order: what goes into its mixing (the model's width); its
   queries, the queries turned, and what the mixing gives (each the heads' widths together); the stream after
   that (the stream's width) and what goes into the feed-forward step (the model's width); the inner values (a
   mixture: every expert's score, then what the experts made, added up); the stream; and, in a layer with a gate,
   the gate (the heads' widths together). ``NOTED_MIXED``: where what the mixing gives starts; ``noted_after``:
   the stream after it; ``noted_inner``: the inner values. A dense step beside a mixture notes, after the dense
   step's inner values: what the router reads (the model's width), every expert's score, what the experts read,
   what they made added up, what the dense step made and what the experts made once normalised (the width, each);
   then the stream. */
#define NOTED_MIXED(m, y) ((m)->width + 2 * heads_width(y))
/* A layer that keeps a matrix notes, in place of the queries and what the mixing gives: each head's query and key
   of length one (the keys' widths together, each), the values (their widths together), how much each head writes
   and keeps (value heads, each), and what is read, the gate's sums and what the step gives (the values' widths
   together, each). */
static inline int64_t noted_after(const model_t *m, const layer_t *y) {
    return y->kind == MATRIX ? m->width + 2 * keys_width(m) + 4 * values_width(m) + 2 * m->value_heads : m->width + 3 * heads_width(y);
}
static inline int64_t noted_inner(const model_t *m, const layer_t *y) { return noted_after(m, y) + stream_width(m) + m->width; }
static inline int64_t noted_of(const model_t *m, const layer_t *y) {
    const int64_t feed = y->beside ? y->gate.outs + y->beside->count + 5 * m->width : y->mixture ? m->width + y->mixture->count : y->gate.outs;
    return noted_inner(m, y) + feed + stream_width(m) + (lets(y) ? heads_width(y) : 0);
}
int64_t noted_in(const model_t *m, int64_t layer) { return noted_of(m, &m->layer[layer]); }  /* for whoever reads the notes */
static inline int64_t *note_of(const pass_t *c, int64_t j) {  /* where position j's notes for this layer go */
    return c->seen ? c->seen + j * c->noted + c->note_at : 0;
}
/* Position j's values, as the products take them: mixed if the model says so, then narrowed. */
static inline void narrowed(const pass_t *c, const int16_t *x, int64_t j, int64_t cols) {
    const int64_t run = c->m->run;
    int32_t wide[cols];
    if (c->m->mix) mix(x + j * cols, cols, c->m->mix, c->m->signs, wide);
    else for (int64_t i = 0; i < cols; i++) wide[i] = x[j * cols + i];
    narrow(wide, cols, run, c->high + j * cols, c->needs & PAIRED ? c->low + (j & ~(int64_t)1) * cols + (j & 1) * 8 : 0, c->steps + j * ((cols + run - 1) / run));
}
static inline given_t given(const pass_t *c, int64_t *out, int64_t step, int64_t *out2, int64_t step2) {
    return (given_t){c->n, c->high, c->low, c->steps, out, step, out2, step2, c->room};
}

/* One product on its own, the way a layer does it: ``n`` positions of the product's columns in, its rows' sums
   after the bias and the shift out (n x outs). For setting the ways of summing against the reference with
   values no text brings. */
void sums_alone(const model_t *m, const product_t *p, const int16_t *x, int64_t n, int64_t *out) {
    room_t room = {{0, 0}, {0, 0}};
    pass_t c = {.m = m, .n = n, .widest = p->outs, .room = &room, .needs = needs_of(m, p, 0, n)};
    c.high = malloc((2 * n + 1) * p->cols); c.low = c.high + n * p->cols;
    c.steps = malloc(sizeof(int32_t) * n * ((p->cols + m->run - 1) / m->run));
    for (int64_t j = 0; j < n; j++) narrowed(&c, x, j, p->cols);
    const given_t g = given(&c, out, p->outs, 0, 0);
    product2(m, p, 0, &g);
    free(c.high); free(c.steps); room_free(&room);
}

/* A number times its sigmoid, of 2^16: the sigmoid from the table, read by the number brought to the table's grid. */
static inline int64_t times_sigmoid(const model_t *m, int64_t n, int64_t to_table) { return n * m->sigmoid[clamp(shift(n, to_table), TOP) + TOP]; }

/* -- several streams to a position (``mixing_t``) ----------------------------------------------------------- */

/* Each stream of each position brought to length one, with its gains; all of them narrowed for the products that take them. */
static void streams_normalised(const pass_t *c, int64_t part, int64_t parts) {
    const model_t *m = c->m;
    const mixing_t *x = c->mx;
    const int64_t width = m->width, all = stream_width(m);
    (void)part; (void)parts;
    POSITIONS(c, j) {
        for (int64_t s = 0; s < m->streams; s++)
            norm(c->h + (c->mixed_from + j) * all + s * width, width, x->gain + s * width, x->bare, x->by, c->normed + j * all + s * width, x->floor[0] ? x->floor : 0);
        narrowed(c, c->normed, j, all);
    }
}
/* The narrow product's sums through the curve, narrowed for the wide product; and, through the table, how much
   goes back to each stream. */
static void streams_narrow(const pass_t *c, int64_t part, int64_t parts) {
    const model_t *m = c->m;
    const mixing_t *x = c->mx;
    const int64_t outs = x->down.outs;
    (void)part; (void)parts;
    POSITIONS(c, j) {
        const int64_t *low = c->big + j * c->widest;
        int16_t *inner = c->inner + j * outs;
        for (int64_t i = 0; i < outs; i++) inner[i] = (int16_t)shift(times_sigmoid(m, clamp(low[i], TOP), x->to_table), 16);
        narrowed(c, c->inner, j, outs);
        for (int64_t s = 0; s < x->back.outs; s++) c->back[j * m->streams + s] = m->sigmoid[clamp(c->more[j * c->widest + s], TOP) + TOP];
    }
}
/* The wide product's sums are, through the table, a weight for every number of every stream: the streams
   weighted and added up, rounded once onto the grid of what the step reads. */
static void streams_mixed(const pass_t *c, int64_t part, int64_t parts) {
    const model_t *m = c->m;
    const mixing_t *mx = c->mx;
    const int64_t width = m->width, streams = m->streams, all = stream_width(m);
    (void)part; (void)parts;
    POSITIONS(c, j) {
        const int64_t *up = c->big + j * c->widest;
        const int16_t *normed = c->normed + j * all;
        int16_t *x = c->x + j * width;
        for (int64_t i = 0; i < width; i++) {
            int64_t total = 0;
            for (int64_t s = 0; s < streams; s++) total += (int64_t)m->sigmoid[clamp(up[s * width + i], TOP) + TOP] * normed[s * width + i];
            x[i] = (int16_t)clamp(shift(total, mx->read), TOP);
        }
        int64_t *note = c->noted_x < 0 ? 0 : note_of(c, j);
        if (note) for (int64_t i = 0; i < width; i++) note[c->noted_x + i] = x[i];
        narrowed(c, c->x, j, width);
    }
}
/* The streams of ``count`` positions (from ``from`` of the pass on) mixed at a place into what the step there
   reads, narrowed for the step's own products: whoever calls has said what those want (``c->needs``), as before
   a normalisation. ``noted``: where in a position's notes what is read goes. */
static void streams_read(pass_t *c, int64_t count, int64_t place, int64_t from, int64_t noted) {
    const model_t *m = c->m;
    const mixing_t *x = &m->mixing[place];
    const product_t *back = x->back.outs ? &x->back : 0;
    const int after = c->needs;
    given_t g;
    c->mx = x; c->mixed_from = from; c->noted_x = noted;
    c->needs = needs_of(m, &x->down, back, count);
    each_position(c, count, streams_normalised);
    g = given(c, c->big, c->widest, c->more, c->widest);
    TIMED(8, product2(m, &x->down, back, &g));
    c->needs = needs_of(m, &x->up, 0, count);
    each_position(c, count, streams_narrow);
    g = given(c, c->big, c->widest, 0, 0);
    TIMED(8, product2(m, &x->up, 0, &g));
    c->needs = after;
    each_position(c, count, streams_mixed);
}
/* What a step made for position j (``made``, the model's width, finer than the stream), times what goes back to
   each stream, rounded once onto the stream's grid and added to that stream as it is brought to the grid after
   the step. */
static inline void streams_take(const pass_t *c, int64_t j, const int64_t *made, int by_stream) {
    const model_t *m = c->m;
    const int64_t width = m->width;
    int32_t *h = c->h + j * stream_width(m);
    for (int64_t s = 0; s < m->streams; s++) {
        const int64_t back = c->back[j * m->streams + s];
        for (int64_t i = 0; i < width; i++) h[s * width + i] = (int32_t)clamp(shift(h[s * width + i], by_stream) + shift(back * made[i], m->back), STREAM);
    }
}
static void streams_after_mixing(const pass_t *c, int64_t part, int64_t parts) {  /* what the layer's first half made goes back */
    const int64_t all = stream_width(c->m);
    (void)part; (void)parts;
    POSITIONS(c, j) {
        streams_take(c, j, c->big + j * c->widest, c->y->stream_in);
        int64_t *note = note_of(c, j);
        if (note) for (int64_t i = 0; i < all; i++) note[noted_after(c->m, c->y) + i] = c->h[j * all + i];
    }
}

static void before_attention(const pass_t *c, int64_t part, int64_t parts) {
    const int64_t width = c->m->width;
    (void)part; (void)parts;
    POSITIONS(c, j) {
        int16_t *x = c->x + j * width;
        reading(c->m, c->h + j * width, width, read_attn(c->y), x);
        int64_t *note = note_of(c, j);
        if (note) for (int64_t i = 0; i < width; i++) note[i] = x[i];
        narrowed(c, c->x, j, width);
    }
}

static void turn_all(const pass_t *c, int64_t part, int64_t parts) {
    const model_t *m = c->m;
    const layer_t *y = c->y;
    const int64_t width = m->width, across = heads_width(y), kv_width = kept_width(y);
    (void)part; (void)parts;
    POSITIONS(c, j) {
        const int64_t at = place_of(c, j);
        const kept_t kept = kept_of(c, whose(c, j));
        int16_t *keys = kept.keys + row_of(&kept, at) * kv_width, *values = kept.values + row_of(&kept, at) * kv_width;  /* (the position's own) */
        int64_t *q = c->big + j * c->widest, *k = c->more + j * c->widest, *v = c->third + j * c->kept, *note = note_of(c, j);
        for (int64_t i = 0; i < across; i++) q[i] = clamp(q[i], TOP);
        if (note) for (int64_t i = 0; i < across; i++) note[width + i] = q[i];
        turn(y, q, y->heads, at, c->q + j * across);
        if (note) for (int64_t i = 0; i < across; i++) note[width + across + i] = c->q[j * across + i];
        for (int64_t i = 0; i < kv_width; i++) k[i] = clamp(k[i], TOP);
        turn(y, k, y->kv_heads, at, keys);
        for (int64_t i = 0; i < kv_width; i++) values[i] = (int16_t)clamp(v[i], TOP);
    }
}

/* The sum of 16-bit numbers within TOP either way against others (a product can reach 2^30, so the sum is 64-bit), and a
   run of 64-bit sums each gaining a 32-bit number times a 16-bit one: the two inner steps of attention. */
static inline __attribute__((always_inline)) int64_t sum16(const int16_t *a, const int16_t *b, int64_t n) {
    int64_t total = 0;
    int64_t i = 0;
#ifdef NEON
    int64x2_t s0 = vdupq_n_s64(0), s1 = s0;
    /* Two products share a 32-bit lane before they go to 64 bits. That needs both to stay within 32767 either way
       (twice 32767 * 32767 is just under 2^31; with -32768 it would be 2^31 itself): every value here is cut off
       at TOP on both sides before it gets this far. */
    for (; i + 16 <= n; i += 16) {
        const int16x8_t x = vld1q_s16(a + i), y = vld1q_s16(b + i), x2 = vld1q_s16(a + i + 8), y2 = vld1q_s16(b + i + 8);
        s0 = vpadalq_s32(s0, vmlal_high_s16(vmull_s16(vget_low_s16(x), vget_low_s16(y)), x, y));
        s1 = vpadalq_s32(s1, vmlal_high_s16(vmull_s16(vget_low_s16(x2), vget_low_s16(y2)), x2, y2));
    }
    for (; i + 8 <= n; i += 8) {
        const int16x8_t x = vld1q_s16(a + i), y = vld1q_s16(b + i);
        s0 = vpadalq_s32(s0, vmull_s16(vget_low_s16(x), vget_low_s16(y)));
        s1 = vpadalq_s32(s1, vmull_high_s16(x, y));
    }
    total = vaddvq_s64(vaddq_s64(s0, s1));
#endif
    for (; i < n; i++) total += (int32_t)a[i] * (int32_t)b[i];
    return total;
}
int64_t sum16_alone(const int16_t *a, const int16_t *b, int64_t n) { return sum16(a, b, n); }  /* for setting it against plain arithmetic */
/* One row against one position, the way a processor with sums of 8-bit products takes it where a lane holds one run
   (elsewhere the plain sum): for setting it against plain arithmetic. */
int64_t row8_alone(const int8_t *row, const int8_t *values, int64_t cols, const int32_t *steps, int64_t run) {
#ifdef DOT8
    return wide8_one(row, values, cols, steps, run);
#else
    int64_t total = 0;
    for (int64_t g = 0, lo = 0; lo < cols; g++, lo += run) {
        int32_t part = 0;
        for (int64_t i = lo; i < (lo + run < cols ? lo + run : cols); i++) part += (int32_t)values[i] * (int32_t)row[i];
        total += (int64_t)part * steps[g];
    }
    return total;
#endif
}
static inline void gain16(int64_t *total, int32_t by, const int16_t *v, int64_t n) {
    int64_t i = 0;
#ifdef NEON
    const int32x2_t b = vdup_n_s32(by);
    for (; i + 8 <= n; i += 8) {
        const int16x8_t x = vld1q_s16(v + i);
        const int32x4_t low = vmovl_s16(vget_low_s16(x)), high = vmovl_high_s16(x);
        vst1q_s64(total + i, vmlal_s32(vld1q_s64(total + i), vget_low_s32(low), b));
        vst1q_s64(total + i + 2, vmlal_s32(vld1q_s64(total + i + 2), vget_high_s32(low), b));
        vst1q_s64(total + i + 4, vmlal_s32(vld1q_s64(total + i + 4), vget_low_s32(high), b));
        vst1q_s64(total + i + 6, vmlal_s32(vld1q_s64(total + i + 6), vget_high_s32(high), b));
    }
#endif
    for (; i < n; i++) total[i] += (int64_t)by * v[i];
}

/* The same gain for many keys at once, 32 values of a head at a time. A weight is below 2^18: the 9 bits at the
   bottom and the 9 above them. Either half times a 16-bit value is below 2^24, so a 32-bit lane takes 127 keys
   of them before it goes to 64 bits, and the values are never widened one by one. ``keys`` are the keys whose
   weight is not nothing, ``low`` and ``high`` the two halves of each one's weight. */
#ifdef NEON
static void gain_keys(int64_t *total, const int64_t *keys, const int16_t *low, const int16_t *high, int64_t count, const int16_t *values, int64_t apart, int64_t head) {
    for (int64_t c = 0; c < head; c += 32)
        for (int64_t from = 0; from < count; from += 127) {
            const int64_t to = from + 127 < count ? from + 127 : count;
            int32x4_t l[8], h[8];
            for (int b = 0; b < 8; b++) l[b] = h[b] = vdupq_n_s32(0);
            for (int64_t k = from; k < to; k++) {
                const int16_t *v = values + keys[k] * apart + c;
                const int16_t wl = low[k], wh = high[k];
                for (int b = 0; b < 4; b++) {
                    const int16x8_t x = vld1q_s16(v + 8 * b);
                    l[2 * b] = vmlal_n_s16(l[2 * b], vget_low_s16(x), wl); l[2 * b + 1] = vmlal_high_n_s16(l[2 * b + 1], x, wl);
                    h[2 * b] = vmlal_n_s16(h[2 * b], vget_low_s16(x), wh); h[2 * b + 1] = vmlal_high_n_s16(h[2 * b + 1], x, wh);
                }
            }
            for (int b = 0; b < 8; b++) {
                int64_t *t = total + c + 4 * b;
                int64x2_t first = vaddw_s32(vld1q_s64(t), vget_low_s32(l[b])), second = vaddw_high_s32(vld1q_s64(t + 2), l[b]);
                vst1q_s64(t, vaddq_s64(first, vshll_n_s32(vget_low_s32(h[b]), 9)));
                vst1q_s64(t + 2, vaddq_s64(second, vshll_high_n_s32(h[b], 9)));
            }
        }
}
/* The same for keys whose weight is below 2^9, which is most of them (the weights of a row add up to about
   2^16): there is no upper half to multiply by. */
static void gain_small(int64_t *total, const int64_t *keys, const int16_t *weights, int64_t count, const int16_t *values, int64_t apart, int64_t head) {
    for (int64_t c = 0; c < head; c += 32)
        for (int64_t from = 0; from < count; from += 127) {
            const int64_t to = from + 127 < count ? from + 127 : count;
            int32x4_t l[8];
            for (int b = 0; b < 8; b++) l[b] = vdupq_n_s32(0);
            for (int64_t k = from; k < to; k++) {
                const int16_t *v = values + keys[k] * apart + c;
                const int16_t w = weights[k];
                for (int b = 0; b < 4; b++) {
                    const int16x8_t x = vld1q_s16(v + 8 * b);
                    l[2 * b] = vmlal_n_s16(l[2 * b], vget_low_s16(x), w); l[2 * b + 1] = vmlal_high_n_s16(l[2 * b + 1], x, w);
                }
            }
            for (int b = 0; b < 8; b++) {
                int64_t *t = total + c + 4 * b;
                vst1q_s64(t, vaddw_s32(vld1q_s64(t), vget_low_s32(l[b])));
                vst1q_s64(t + 2, vaddw_high_s32(vld1q_s64(t + 2), l[b]));
            }
        }
}
#endif

/* Each position looks back at itself and everything before it, and at nothing after it, though the keys and
   values of the positions read with it are already there. What is taken is a head of a position. A pass of
   few positions (one token of one job, of a few jobs: up to half as many as there are threads) hands the heads
   out one by one: it then looks back on as many threads as there are, and looking back is what a long text
   makes a token cost. With more positions, a position's heads are taken together (``finish``) and the thread
   that has them goes on to what comes after for that position. */
/* What every head of position j mixed, as the product after it takes it. */
static inline void looked_back(const pass_t *c, int64_t j) {
    const model_t *m = c->m;
    const int64_t across = heads_width(c->y);
    int16_t *mixed = c->mixed + j * across;
    int64_t *note = note_of(c, j);
    if (lets(c->y)) {  /* each number times what its gate lets through, of 2^16 */
        const int16_t *let = c->let + j * across;
        for (int64_t i = 0; i < across; i++) mixed[i] = (int16_t)clamp(shift((int64_t)mixed[i] * m->sigmoid[let[i] + TOP], c->y->by_let), TOP);
    }
    if (note) for (int64_t i = 0; i < across; i++) note[NOTED_MIXED(m, c->y) + i] = mixed[i];
    narrowed(c, c->mixed, j, across);
}
/* A query's sums with ``count`` keys that lie a row after another, each brought to the scores' grid: into ``score``,
   and the best of them and of ``best`` given back. */
static inline int64_t scored(const int16_t *mine, const int16_t *theirs, int64_t kv_width, int64_t head, int by, int64_t count, int64_t *score, int64_t best) {
    if (head == 64)  /* the usual sizes: said outright, so that nothing is asked on the way through a head */
        for (int64_t t = 0; t < count; t++) {
            score[t] = clamp(shift(sum16(mine, theirs + t * kv_width, 64), by), STREAM);
            if (score[t] > best) best = score[t];
        }
    else if (head == 128)
        for (int64_t t = 0; t < count; t++) {
            score[t] = clamp(shift(sum16(mine, theirs + t * kv_width, 128), by), STREAM);
            if (score[t] > best) best = score[t];
        }
    else
        for (int64_t t = 0; t < count; t++) {
            score[t] = clamp(shift(sum16(mine, theirs + t * kv_width, head), by), STREAM);
            if (score[t] > best) best = score[t];
        }
    return best;
}
static void attend(const pass_t *c, int64_t part, int64_t parts) {
    const model_t *m = c->m;
    const layer_t *y = c->y;
    const int64_t width = heads_width(y), head = y->head, share = y->heads / y->kv_heads, kv_width = kept_width(y);  /* (width: of a position's heads together) */
    int64_t most = 0;  /* the longest any position looks back, itself counted */
    for (int64_t j = 0; j < c->n; j++) if (place_of(c, j) + 1 > most) most = place_of(c, j) + 1;
    int64_t *score = malloc(sizeof(int64_t) * most), *total = malloc(sizeof(int64_t) * head);  /* this part's own */
    int32_t *weight = malloc(sizeof(int32_t) * most);
    int64_t *kept = malloc(sizeof(int64_t) * 3 * most), *large = kept + most, *little = large + most;
    int16_t *low = malloc(sizeof(int16_t) * 3 * most), *high = low + most, *lesser = high + most;
    const int64_t units = c->n * y->heads;
    (void)part; (void)parts; (void)width;
    for (int64_t first; (first = atomic_fetch_add(c->next, c->some)) < units; )
        for (int64_t unit = first; unit < first + c->some && unit < units; unit++) {
            const int64_t j = unit / y->heads, hd = unit % y->heads;
            const kept_t of = kept_of(c, whose(c, j));
            const int16_t *keys = of.keys, *values = of.values;
            const int64_t at = place_of(c, j);
            int16_t *mixed = c->mixed + j * width;
            const int64_t from = (hd / share) * head;
            const int16_t *mine = c->q + j * width + hd * head, *theirs = keys + from;
            int64_t best = -((int64_t)1 << 62);
            /* the positions looked at: every one up to its own; or, in a layer that chooses, the ones chosen for it */
            const int32_t *looks = c->choosing && c->looking[j] >= 0 ? c->looks + j * (m->budget + m->group) : 0;
            /* ... or, in a layer that looks at its last positions only, itself and the ones just before it */
            const int64_t since = !looks && y->window && at + 1 > y->window ? at + 1 - y->window : 0;
            const int64_t reach = looks ? c->looking[j] : at + 1 - since;
            /* ... which lie one row after another from the first of them, and, where the rows are a ring that these
               positions go round the end of, from its first row on: ``lap`` is the position in the first row as the
               first of them has it, ``round`` the first of them to lie in it again (past ``at`` where none does) */
            const int64_t lap = since - (since - of.from) % of.rows, round = lap + of.rows < at + 1 ? lap + of.rows : at + 1;
            if (looks)
                for (int64_t i = 0; i < reach; i++) {
                    score[i] = clamp(shift(sum16(mine, theirs + looks[i] * kv_width, head), y->by_scores), STREAM);
                    if (score[i] > best) best = score[i];
                }
            else {  /* the rows from the first of them to the last row, then (if any) those from the first row on */
                best = scored(mine, theirs + (since - lap) * kv_width, kv_width, head, y->by_scores, round - since, score, best);
                best = scored(mine, theirs, kv_width, head, y->by_scores, at + 1 - round, score + (round - since), best);
            }
            /* what each key counts for, before they are made to add up to one; a key that counts for nothing is
               written over by the next */
            int64_t all = 0;
            int64_t some = 0;
            /* (``kept``: the row each lies in; the rows up to the last one, then those from the first on) */
            for (int64_t t = 0, turns = looks ? reach : round - since, row = since - lap; t < reach; row = -turns, turns = reach)
                for (; t < turns; t++) {
                    int64_t index = shift(best - score[t], y->fine - 7);  /* how far under the best, in 128ths */
                    const int32_t e = m->exp[index > 2560 ? 2560 : index];
                    all += e;
                    kept[some] = looks ? looks[t] : row + t; weight[some] = e;
                    some += e != 0;
                }
            const int k_ = (int)bits_past_12(all);
            const int64_t r = over_total(all, k_);
            /* a weight is under 2^18 (at most all * r >> (k + 7), with all >> k under 2^12 and r at most 2^12), so it
               fits 32 bits; times a 16-bit value it does not, so the sums below are 64-bit. The keys go two ways:
               those whose weight is below 2^9, and the rest, in two halves of 9 bits. */
            int64_t larges = 0, littles = 0, fits = head % 32 == 0;
            for (int64_t i = 0; i < some; i++) {
                const int32_t w = (int32_t)share_of(weight[i], r, k_);
                weight[i] = w;
                fits &= w < (1 << 18);
                little[littles] = kept[i]; lesser[littles] = (int16_t)w;
                littles += (w != 0) & (w < 512);
                large[larges] = kept[i]; low[larges] = (int16_t)(w & 511); high[larges] = (int16_t)(w >> 9);
                larges += w >= 512;
            }
            for (int64_t i = 0; i < head; i++) total[i] = 0;
#ifdef NEON
            if (fits) {
                gain_keys(total, large, low, high, larges, values + from, kv_width, head);
                gain_small(total, little, lesser, littles, values + from, kv_width, head);
            }
#else
            fits = 0;
#endif
            if (!fits)
                for (int64_t i = 0; i < some; i++)
                    if (weight[i]) gain16(total, weight[i], values + kept[i] * kv_width + from, head);
            for (int64_t i = 0; i < head; i++) mixed[hd * head + i] = (int16_t)clamp(shift(total[i], y->by_mixed), TOP);
            if (c->finish && hd == y->heads - 1) looked_back(c, j);
        }
    free(score); free(total); free(weight); free(kept); free(low);
}
/* Where looking back did not finish its positions (their heads went to different threads): each of them now. */
static void after_attention(const pass_t *c, int64_t part, int64_t parts) {
    (void)part; (void)parts;
    POSITIONS(c, j) looked_back(c, j);
}

/* Attention on its own, for setting it against the reference's with values no text brings: ``n`` positions'
   turned q (n x width), and their keys and values (n x kv width each), give what is mixed for each (n x width). */
void attend_alone(const model_t *m, int64_t layer, const int16_t *q, int16_t *keys, int16_t *values, int64_t n, int16_t *mixed) {
    static const int64_t first = 0;  /* (the one layer's keys begin where the memory does) */
    const layer_t *y = &m->layer[layer];
    state_t s = {.read = 0, .room = n, .keys = keys, .values = values, .start = &first, .rows = &n};
    atomic_long next = 0;
    room_t room = {{0, 0}, {0, 0}};
    pass_t c = {.m = m, .s = &s, .y = y, .n = n, .q = (int16_t *)q, .mixed = mixed, .widest = heads_width(y), .room = &room, .next = &next, .some = n * y->heads};
    attend(&c, 0, 1);
}

static void before_mlp(const pass_t *c, int64_t part, int64_t parts) {
    const int64_t width = c->m->width;
    (void)part; (void)parts;
    POSITIONS(c, j) {
        int32_t *h = c->h + j * width;
        int64_t *o = c->big + j * c->widest;
        int16_t *x = c->x + j * width;
        int64_t *note = note_of(c, j);
        joins(c->m, h, o, width, c->y->stream_in, c->y->gain_back_attn, c->y->each_back_attn, c->y->floor_back_attn);
        if (note) for (int64_t i = 0; i < width; i++) note[noted_after(c->m, c->y) + i] = h[i];
        reading(c->m, h, width, read_mlp(c->y), x);
        if (note) for (int64_t i = 0; i < width; i++) note[noted_after(c->m, c->y) + width + i] = x[i];
        narrowed(c, c->x, j, width);
        const beside_t *b = c->y->beside;
        if (b) {  /* the router and the experts read the stream as it stands here too, each through its own gains */
            reading_asked(c->m, h, width, b, c->asked + j * width);
            reading(c->m, h, width, (read_t){b->gain_read, b->each_read, 0, 0, b->floor_read}, c->read + j * width);
        }
    }
}
/* What a layer's two halves and the scores read of the stream: the stream normalised, or several streams mixed.
   (Before the second half, what the first made is joined to the stream first.) */
static void first_half_reads(pass_t *c, int64_t count) {
    if (c->m->streams > 1) streams_read(c, count, 2 * c->l, 0, 0);
    else each_position(c, count, before_attention);
}
static void second_half_reads(pass_t *c, int64_t count) {
    if (c->m->streams > 1) {
        const int after = c->needs;
        each_position(c, count, streams_after_mixing);
        c->needs = after;
        streams_read(c, count, 2 * c->l + 1, 0, noted_after(c->m, c->y) + stream_width(c->m));
    } else each_position(c, count, before_mlp);
}

#ifdef NEON
static inline int32x4_t within(int64x2_t a, int64x2_t b) {  /* four 64-bit numbers cut off at TOP either way, as 32-bit ones */
    const int32x4_t v = vcombine_s32(vqmovn_s64(a), vqmovn_s64(b));
    return vmaxq_s32(vminq_s32(v, vdupq_n_s32(TOP)), vdupq_n_s32(-TOP));
}
#endif
/* One position's feed-forward step between its products: the curve of the gate (looked up), times up, on the
   grid of what goes into down. */
static void curve_of(const layer_t *y, const int64_t *gate, const int64_t *up, int64_t outs, int16_t *inner, int32_t *halved) {
    int64_t i = 0;
    if (y->down_by) {  /* on the finest 16-bit grid the position's largest number fits: halved so many times, rounded once from the product as it is */
        int64_t largest = 0;
        for (i = 0; i < outs; i++) {
            const int64_t p = (int64_t)y->curve[clamp(gate[i], TOP) + TOP] * clamp(up[i], TOP), size = p < 0 ? -p : p;
            if (size > largest) largest = size;
        }
        const int64_t times = halved_to_15_bits(largest);
        for (i = 0; i < outs; i++) inner[i] = (int16_t)clamp(shift((int64_t)y->curve[clamp(gate[i], TOP) + TOP] * clamp(up[i], TOP), times), TOP);
        *halved = (int32_t)times;
        return;
    }
#ifdef NEON
    /* Eight at a time around the looking up. The curve's value times up (cut off at TOP) is below 2^30, so a 32-bit
       lane holds it. The shift rounds halves upward as ``shift`` does; where it is to the left and the lane would
       run over, it stops at the lane's limit instead, which is past TOP on the same side, so the cut-off that
       follows gives what the plain arithmetic gives. */
    const int32x4_t tops = vdupq_n_s32(TOP), back = vdupq_n_s32(-y->by_inner);
    if (y->by_inner > -32 && y->by_inner < 32)
    for (; i + 8 <= outs; i += 8) {
        int32_t at[8]; int16_t found[8];
        vst1q_s32(at, vaddq_s32(within(vld1q_s64(gate + i), vld1q_s64(gate + i + 2)), tops));
        vst1q_s32(at + 4, vaddq_s32(within(vld1q_s64(gate + i + 4), vld1q_s64(gate + i + 6)), tops));
        for (int k = 0; k < 8; k++) found[k] = y->curve[at[k]];
        const int16x8_t c = vld1q_s16(found);
        const int32x4_t u0 = within(vld1q_s64(up + i), vld1q_s64(up + i + 2)), u1 = within(vld1q_s64(up + i + 4), vld1q_s64(up + i + 6));
        int32x4_t p0 = vqrshlq_s32(vmulq_s32(vmovl_s16(vget_low_s16(c)), u0), back), p1 = vqrshlq_s32(vmulq_s32(vmovl_high_s16(c), u1), back);
        p0 = vmaxq_s32(vminq_s32(p0, tops), vnegq_s32(tops)); p1 = vmaxq_s32(vminq_s32(p1, tops), vnegq_s32(tops));
        vst1q_s16(inner + i, vcombine_s16(vmovn_s32(p0), vmovn_s32(p1)));
    }
#endif
    for (; i < outs; i++) {
        int64_t curve = y->curve[clamp(gate[i], TOP) + TOP];
        inner[i] = (int16_t)clamp(shift(curve * clamp(up[i], TOP), y->by_inner), TOP);
    }
}
/* For setting it against plain arithmetic. Gives how many times the position's values were halved (0 in a layer with one grid for them). */
int64_t curve_alone(const model_t *m, int64_t layer, const int64_t *gate, const int64_t *up, int64_t outs, int16_t *inner) {
    int32_t halved = 0;
    curve_of(&m->layer[layer], gate, up, outs, inner, &halved);
    return halved;
}

static void curve_all(const pass_t *c, int64_t part, int64_t parts) {
    const layer_t *y = c->y;
    const int64_t outs = y->gate.outs;
    (void)part; (void)parts;
    POSITIONS(c, j) {
        const int64_t *gate = c->big + j * c->widest, *up = c->more + j * c->widest;
        int16_t *inner = c->inner + j * outs;
        curve_of(y, gate, up, outs, inner, c->halved + j);
        int64_t *note = note_of(c, j);
        if (note) for (int64_t i = 0; i < outs; i++) note[noted_inner(c->m, c->y) + i] = inner[i];
        narrowed(c, c->inner, j, outs);
    }
}

static void after_mlp(const pass_t *c, int64_t part, int64_t parts) {
    const int64_t width = c->m->width;
    (void)part; (void)parts;
    POSITIONS(c, j) {
        int32_t *h = c->h + j * width;
        int64_t *down = c->big + j * c->widest;
        int64_t *note = note_of(c, j);
        const int32_t *by = c->y->down_by;  /* the sums as they are, onto the stream's grid from the position's own: rounded once */
        if (by) for (int64_t i = 0; i < width; i++) down[i] = shift(down[i], (int64_t)by[i] - c->halved[j]);
        joins(c->m, h, down, width, c->y->stream_mid, c->y->gain_back_mlp, c->y->each_back_mlp, c->y->floor_back_mlp);
        if (note) for (int64_t i = 0; i < width; i++) note[noted_inner(c->m, c->y) + c->y->gate.outs + i] = h[i];
    }
}
static void streams_after_mlp(const pass_t *c, int64_t part, int64_t parts) {  /* the same where what was made goes back to several streams */
    const int64_t all = stream_width(c->m);
    (void)part; (void)parts;
    POSITIONS(c, j) {
        streams_take(c, j, c->big + j * c->widest, c->y->stream_mid);
        int64_t *note = note_of(c, j);
        if (note) for (int64_t i = 0; i < all; i++) note[noted_inner(c->m, c->y) + c->y->gate.outs + i] = c->h[j * all + i];
    }
}

/* -- a feed-forward step that is a mixture of experts ------------------------------------------------- */

/* The ``chosen`` best-scoring of ``count`` experts, best first; of equal scores the lower-numbered. Nothing but
   this says which of two experts scored alike a position goes through, and every engine has to choose alike. */
static void choose(const int64_t *scores, int64_t count, int64_t chosen, int32_t *picked) {
    unsigned char taken[count];
    memset(taken, 0, (size_t)count);
    for (int64_t s = 0; s < chosen; s++) {
        int64_t best = -1;
        for (int64_t e = 0; e < count; e++)
            if (!taken[e] && (best < 0 || clamp(scores[e], TOP) > clamp(scores[best], TOP))) best = e;
        taken[best] = 1;
        picked[s] = (int32_t)best;
    }
}

/* What a position's chosen experts count for, of 2^16. One function to a way of weighting them; a model's file
   says which by its number here. */
typedef void (*mixing_fn)(const model_t *m, const int64_t *scores, int64_t count, const int32_t *picked, int64_t chosen, int64_t fine, int64_t *weight);
/* A score's part before the parts are made to add up: how far it is under the best, in 128ths, read from the
   table of exp. As attention's weights begin. */
static inline int64_t part_of(const model_t *m, int64_t best, int64_t score, int64_t fine) {
    const int64_t index = shift(best - clamp(score, TOP), fine - 7);
    return m->exp[index > 2560 ? 2560 : index];
}
/* The softmax of the chosen experts' own scores: each one's part over the chosen ones' sum, by a 12-bit reciprocal. */
static void softmax_of_chosen(const model_t *m, const int64_t *scores, int64_t count, const int32_t *picked, int64_t chosen, int64_t fine, int64_t *weight) {
    (void)count;
    const int64_t best = clamp(scores[picked[0]], TOP);
    int64_t all = 0;
    for (int64_t s = 0; s < chosen; s++) { weight[s] = part_of(m, best, scores[picked[s]], fine); all += weight[s]; }
    const int64_t past = bits_past_12(all), over = over_total(all, past);
    for (int64_t s = 0; s < chosen; s++) weight[s] = share_of(weight[s], over, past);
}
/* What each chosen expert has of the softmax over every expert, as it is: each one's part over the sum of all
   the experts' parts. The chosen ones then count for less than 2^16 together. */
static void softmax_of_all(const model_t *m, const int64_t *scores, int64_t count, const int32_t *picked, int64_t chosen, int64_t fine, int64_t *weight) {
    const int64_t best = clamp(scores[picked[0]], TOP);  /* the best of the chosen is the best of all */
    int64_t all = 0;
    for (int64_t e = 0; e < count; e++) all += part_of(m, best, scores[e], fine);
    const int64_t past = bits_past_12(all), over = over_total(all, past);
    for (int64_t s = 0; s < chosen; s++) weight[s] = share_of(part_of(m, best, scores[picked[s]], fine), over, past);
}
static const mixing_fn mixings[] = {softmax_of_chosen, softmax_of_all};
int64_t mixings_known(void) { return (int64_t)(sizeof(mixings) / sizeof(mixings[0])); }  /* for whoever loads a model to refuse one weighted a way this build has not */

/* What one expert's products work in, for the positions that chose it. It grows to the largest group asked of it. */
typedef struct expert_room {
    int64_t positions, wide;
    int16_t *x, *inner; int8_t *high; int32_t *steps, *halved; int64_t *gate, *up, *down;
    room_t room;
} expert_room_t;
static void expert_room_free(expert_room_t *r) {
    free(r->x); free(r->inner); free(r->high); free(r->steps); free(r->halved); free(r->gate); free(r->up); free(r->down); room_free(&r->room);
}
static void expert_room_for(expert_room_t *r, int64_t n, int64_t width, int64_t inner, int64_t run) {
    const int64_t wide = width > inner ? width : inner;
    if (r->positions >= n && r->wide >= wide) return;
    if (n < r->positions) n = r->positions;
    free(r->x); free(r->inner); free(r->high); free(r->steps); free(r->halved); free(r->gate); free(r->up); free(r->down);
    r->x = malloc(sizeof(int16_t) * (size_t)(n * wide)); r->inner = malloc(sizeof(int16_t) * (size_t)(n * wide));
    r->halved = malloc(sizeof(int32_t) * (size_t)n);
    r->high = malloc((size_t)((2 * n + 1) * wide));  /* the values narrowed, and in pairs of positions after them: as a pass has them */
    r->steps = malloc(sizeof(int32_t) * (size_t)(n * ((wide + run - 1) / run)));
    r->gate = malloc(sizeof(int64_t) * (size_t)(n * wide)); r->up = malloc(sizeof(int64_t) * (size_t)(n * wide)); r->down = malloc(sizeof(int64_t) * (size_t)(n * wide));
    r->positions = n; r->wide = wide;
}

/* A layer's choices, by expert; and what its experts are: their products (three to an expert), the values they
   read (a position's row after another), the layer with their curve where the layer's own is (and, where a
   position's inner values are on a grid of its own, something for its ``down_by``), the shift after each row's
   sum of each expert's down where the sums come as they are (experts x width; else 0), and what an expert makes is
   cut off at. */
typedef struct {
    const pass_t *c;
    const product_t *experts;
    const int16_t *x;
    const layer_t *as;
    const int32_t *down_by;
    int64_t most;
    const int32_t *list;        /* the experts some position chose */
    const int32_t *starts;      /* expert list[t]'s positions are who[starts[t]] .. who[starts[t + 1] - 1] */
    const int32_t *who, *slot;  /* and each is that position's slot-th choice */
    const int64_t *weight;      /* position j's s-th choice counts for weight[j * chosen + s], of 2^16 */
    int64_t touched;
    const model_t *alone;       /* where the experts are handed out to threads: the model with one thread, for what is done within one */
    atomic_long *next;          /* and the next expert no thread has taken */
} chosen_t;

/* One expert over the positions that chose it: its gate and up, the layer's curve, its down. A dense layer's
   steps, with as many positions as chose this expert, so each product goes the way a call of that many goes.
   What it made of each position goes where that position's choices are kept, times what this one counts for. */
static void expert_over(const chosen_t *g, const model_t *m, expert_room_t *r, int64_t t) {
    const pass_t *c = g->c;
    const layer_t *y = g->as;
    const product_t *gate = &g->experts[3 * g->list[t]], *up = gate + 1, *down = gate + 2;
    const int64_t n = g->starts[t + 1] - g->starts[t], width = m->width, inner = gate->outs, chosen = c->chosen;  /* a position's places: its choices, and the shared expert's if there is one */
    const int32_t *who = g->who + g->starts[t], *slot = g->slot + g->starts[t];
    expert_room_for(r, n, width, inner, m->run);
    pass_t e = {.m = m, .n = n, .high = r->high, .low = r->high + n * r->wide, .steps = r->steps, .room = &r->room, .needs = needs_of(m, gate, up, n)};
    for (int64_t j = 0; j < n; j++) memcpy(r->x + j * width, g->x + who[j] * width, sizeof(int16_t) * (size_t)width);
    for (int64_t j = 0; j < n; j++) narrowed(&e, r->x, j, width);
    given_t given1 = given(&e, r->gate, inner, r->up, inner);
    TIMED(2, product2(m, gate, up, &given1));
    e.needs = needs_of(m, down, 0, n);
    for (int64_t j = 0; j < n; j++) {
        curve_of(y, r->gate + j * inner, r->up + j * inner, inner, r->inner + j * inner, r->halved + j);  /* (on the layer's grid, or the position's own: as ``as`` says) */
        narrowed(&e, r->inner, j, inner);
    }
    given1 = given(&e, r->down, width, 0, 0);
    TIMED(3, product2(m, down, 0, &given1));
    const int32_t *by = g->down_by ? g->down_by + g->list[t] * width : 0;  /* the sums as they are, from the position's own grid: rounded once */
    for (int64_t j = 0; j < n; j++) {
        const int64_t counts = g->weight[who[j] * chosen + slot[j]], *made = r->down + j * width, most = g->most;
        int64_t *to = c->made + (who[j] * chosen + slot[j]) * width;
        if (by) for (int64_t i = 0; i < width; i++) to[i] = clamp(shift(made[i], (int64_t)by[i] - r->halved[j]), most) * counts;
        else for (int64_t i = 0; i < width; i++) to[i] = clamp(made[i], most) * counts;
    }
}

/* Whether a layer's experts are handed out to the threads, an expert to a thread and nothing handed out within
   one; or taken one after another, each product handed out as a dense layer's is. Many small experts leave a
   thread little to share within one: a product's rows cut into as many pieces as there are threads, eight times
   over, cost more to hand out than to sum. A few large ones leave threads idle if each has only one. So: an
   expert a thread when there are at least as many experts as threads. (Timed on one machine, three shapes, and
   on a busy one: 128 experts with 8 to a position, 32 with 4, 8 with 2. To be timed again on a quiet one and on
   another processor; what would do for every shape is to hand out the rows of all the chosen experts together.) */
static int experts_apart(const pass_t *c, int64_t touched) {
#ifdef EXPERTS_IN_TURN  /* a build for timing the other way */
    (void)c; (void)touched;
    return 0;
#else
    return touched >= c->threads && c->threads > 1;
#endif
}
static void experts_share(void *given, int64_t part, int64_t parts) {
    (void)parts;
    const chosen_t *g = given;
    for (int64_t t; (t = atomic_fetch_add(g->next, 1)) < g->touched; ) expert_over(g, g->alone, &g->c->expert_room[part], t);
}

/* A layer's chosen experts, each over the positions that chose it, into ``c->made``: a position's places one
   after another (``c->chosen`` of them), each what that expert made of it times what it counts for.
   ``picked``: count x chosen, each position's choices; ``starts``: for expert e, at e + 1, how many positions chose
   it (it is added up here). ``whose``: the experts and what they read (``chosen_t``), and each choice's weight. */
static void experts_over(pass_t *c, int64_t count, int64_t experts, int64_t chosen, const int32_t *picked, int32_t *starts, const chosen_t *whose) {
    const model_t *m = c->m;
    int32_t *who = malloc(sizeof(int32_t) * (size_t)(count * chosen) * 2), *slot = who + count * chosen;
    int32_t *list = malloc(sizeof(int32_t) * (size_t)experts * 2), *next = list + experts;
    /* the same choices by expert: where each expert's positions start, then the positions */
    int64_t touched = 0;
    for (int64_t e = 0; e < experts; e++) { if (starts[e + 1]) list[touched++] = (int32_t)e; starts[e + 1] += starts[e]; }
    memcpy(next, starts, sizeof(int32_t) * (size_t)experts);
    for (int64_t j = 0; j < count; j++)
        for (int64_t s = 0; s < chosen; s++) {
            const int32_t at = next[picked[j * chosen + s]]++;
            who[at] = (int32_t)j; slot[at] = (int32_t)s;
        }
    /* ``starts`` is by expert; by the experts chosen at all it is the same numbers with the gaps left out */
    int32_t *of_chosen = malloc(sizeof(int32_t) * (size_t)(touched + 1));
    for (int64_t t = 0; t < touched; t++) of_chosen[t] = starts[list[t]];
    of_chosen[touched] = (int32_t)(count * chosen);
    chosen_t by_expert = *whose;
    by_expert.list = list; by_expert.starts = of_chosen; by_expert.who = who; by_expert.slot = slot; by_expert.touched = touched;
    if (experts_apart(c, touched)) {
        /* On a thread of its own, an expert's products are not handed out again (a second hand-out from within the
           first would wait for it), are not counted from several threads at once, and are not timed apart. */
        model_t alone = *m;
        atomic_long taken = 0;
        alone.threads = alone.threads_one = 1; alone.done = 0; alone.spent = 0;
        by_expert.alone = &alone; by_expert.next = &taken;
        TIMED(7, hand_out(m, touched < c->threads ? touched : c->threads, experts_share, (void *)&by_expert));
        if (m->done)
            for (int64_t t = 0; t < touched; t++) {
                const product_t *gate = &whose->experts[3 * list[t]];
                const int64_t n = of_chosen[t + 1] - of_chosen[t];
                m->done[way_of(m, gate, gate + 1, n) - ways]++; m->done[way_of(m, gate + 2, 0, n) - ways]++;
            }
    } else {
        for (int64_t t = 0; t < touched; t++) expert_over(&by_expert, m, c->expert_room, t);
    }
    free(who); free(list); free(of_chosen);
}

/* The shared expert's step between its products, for every position: its own curve of its gate, times its up. */
static void shared_inner(const pass_t *c, int64_t part, int64_t parts) {
    const mixture_t *x = c->y->mixture;
    const int64_t outs = x->shared[0].outs;
    layer_t as = *c->y;  /* the layer, with the shared expert's curve where the chosen experts' is */
    as.curve = x->shared_curve; as.by_inner = x->by_shared_inner;
    (void)part; (void)parts;
    POSITIONS(c, j) {
        curve_of(&as, c->big + j * c->widest, c->more + j * c->widest, outs, c->inner + j * outs, 0);
        narrowed(c, c->inner, j, outs);
    }
}

/* Each position's chosen experts added up, rounded once onto the stream's grid, and joined to the stream. (Where
   a position keeps several streams: rounded onto the finer grid, and what goes back to each joined to it.) */
static void mixture_joins(const pass_t *c, int64_t part, int64_t parts) {
    const int64_t width = c->m->width, all = stream_width(c->m), chosen = c->chosen, count = c->y->mixture->count;
    const int joined = c->y->mixture->joined, several = c->m->streams > 1;
    (void)part; (void)parts;
    POSITIONS(c, j) {
        int32_t *h = c->h + j * all;
        const int64_t *made = c->made + j * chosen * width;
        int64_t *note = note_of(c, j);
        int64_t together[several ? width : 1];
        for (int64_t i = 0; i < width; i++) {
            int64_t total = 0;
            for (int64_t s = 0; s < chosen; s++) total += made[s * width + i];
            total = shift(total, joined);
            if (note) note[noted_inner(c->m, c->y) + count + i] = total;
            if (several) together[i] = total;
            else h[i] = (int32_t)clamp(shift(h[i], c->y->stream_mid) + total, c->m->most);
        }
        if (several) streams_take(c, j, together, c->y->stream_mid);
        if (note) for (int64_t i = 0; i < all; i++) note[noted_inner(c->m, c->y) + width + count + i] = h[i];
    }
}

/* The feed-forward step of a layer that is a mixture, for the ``count`` positions of a pass, their values
   normalised and narrowed already (``before_mlp``). A position's result is that position's alone: an expert is
   taken over all the positions that chose it at once, which gives what a position at a time gives. */
static void mixture_step(pass_t *c, int64_t count) {
    const model_t *m = c->m;
    const mixture_t *x = c->y->mixture;
    const int64_t width = m->width, chosen = x->chosen, places = through(x);
    given_t g = given(c, c->big, c->widest, 0, 0);
    TIMED(2, product2(m, &x->route, 0, &g));
    if (x->shared) {  /* what the shared expert counts for: one more row against the same values */
        g = given(c, c->more, c->widest, 0, 0);
        TIMED(2, product2(m, &x->share, 0, &g));
    }
    int32_t *picked = malloc(sizeof(int32_t) * (size_t)(count * chosen));
    int32_t *starts = calloc((size_t)(x->count + 1), sizeof(int32_t));
    int64_t *weight = malloc(sizeof(int64_t) * (size_t)(count * places));
    for (int64_t j = 0; j < count; j++) {
        const int64_t *scores = c->big + j * c->widest;
        int64_t *note = note_of(c, j);
        if (note) for (int64_t e = 0; e < x->count; e++) note[noted_inner(c->m, c->y) + e] = clamp(scores[e], TOP);
        choose(scores, x->count, chosen, picked + j * chosen);
        mixings[x->mixing](m, scores, x->count, picked + j * chosen, chosen, x->fine, weight + j * places);
        if (x->shared) weight[j * places + chosen] = x->sigmoid[clamp(c->more[j * c->widest], TOP) + TOP];
        for (int64_t s = 0; s < chosen; s++) starts[picked[j * chosen + s] + 1]++;
    }
    c->chosen = places;
    if (x->shared) {
        /* The shared expert, over every position: a dense layer's steps, its products handed out as a dense layer's
           are (it is as large as several of the others), into each position's last place. */
        g = given(c, c->big, c->widest, c->more, c->widest);
        TIMED(2, product2(m, &x->shared[0], &x->shared[1], &g));
        c->needs = needs_of(m, &x->shared[2], 0, count);
        each_position(c, count, shared_inner);
        g = given(c, c->big, c->widest, 0, 0);
        TIMED(3, product2(m, &x->shared[2], 0, &g));
        for (int64_t j = 0; j < count; j++) {
            const int64_t counts = weight[j * places + chosen], *made = c->big + j * c->widest, most = x->most;
            int64_t *to = c->made + (j * places + chosen) * width;
            for (int64_t i = 0; i < width; i++) to[i] = clamp(made[i], most) * counts;
        }
    }
    const chosen_t whose = {.c = c, .experts = x->experts, .x = c->x, .as = c->y, .most = x->most, .weight = weight};
    experts_over(c, count, x->count, chosen, picked, starts, &whose);
    each_position(c, count, mixture_joins);
    free(picked); free(starts); free(weight);
}

/* -- a feed-forward step that is a dense step beside a mixture of experts (``beside_t``) ------------------ */

/* What the dense step made of each position (its last product's sums, from the position's own grid, rounded once),
   cut off, over its root and through its gains: kept until what the experts made is added to it. */
static void beside_dense(const pass_t *c, int64_t part, int64_t parts) {
    const layer_t *y = c->y;
    const beside_t *b = y->beside;
    const int64_t width = c->m->width;
    (void)part; (void)parts;
    POSITIONS(c, j) {
        const int64_t *down = c->big + j * c->widest;
        int64_t *made = c->dense + j * width, *note = note_of(c, j);
        for (int64_t i = 0; i < width; i++) made[i] = clamp(shift(down[i], (int64_t)y->down_by[i] - c->halved[j]), WRITTEN);
        once_over_root(made, width, b->floor_dense, 1, b->gain_dense, b->each_dense, 0, WRITTEN, made);
        if (note) for (int64_t i = 0; i < width; i++) note[noted_inner(c->m, y) + y->gate.outs + b->count + 3 * width + i] = made[i];
    }
}
/* Every expert's score for each position, where sums lie. */
static void beside_routed(const pass_t *c, int64_t part, int64_t parts) {
    const beside_t *b = c->y->beside;
    const int64_t width = c->m->width;
    (void)part; (void)parts;
    POSITIONS(c, j) {
        int64_t *scores = c->big + j * c->widest, *note = note_of(c, j);
        routed(b, c->asked + j * width, width, scores);
        if (note) {
            int64_t *mine = note + noted_inner(c->m, c->y) + c->y->gate.outs;
            for (int64_t i = 0; i < width; i++) { mine[i] = c->asked[j * width + i]; mine[width + b->count + i] = c->read[j * width + i]; }
            for (int64_t e = 0; e < b->count; e++) mine[width + e] = clamp(scores[e], TOP);
        }
    }
}
/* Each position's chosen experts added up and rounded once onto the grid of what the experts make; that cut off,
   over its root and through its gains; what the dense step made added to it; and the sum joined to the stream as
   what any step makes is. */
static void beside_joins(const pass_t *c, int64_t part, int64_t parts) {
    const layer_t *y = c->y;
    const beside_t *b = y->beside;
    const int64_t width = c->m->width, chosen = b->chosen;
    (void)part; (void)parts;
    POSITIONS(c, j) {
        const int64_t *made = c->made + j * chosen * width, *dense = c->dense + j * width;
        int64_t *note = note_of(c, j), *mine = note ? note + noted_inner(c->m, y) + y->gate.outs + b->count + 2 * width : 0;
        int64_t together[width];
        for (int64_t i = 0; i < width; i++) {
            int64_t total = 0;
            for (int64_t s = 0; s < chosen; s++) total += made[s * width + i];
            together[i] = shift(total, b->joined);
            if (mine) mine[i] = together[i];
            together[i] = clamp(together[i], WRITTEN);
        }
        once_over_root(together, width, b->floor_made, 1, b->gain_made, b->each_made, 0, WRITTEN, together);
        if (mine) for (int64_t i = 0; i < width; i++) mine[2 * width + i] = together[i];
        for (int64_t i = 0; i < width; i++) together[i] += dense[i];
        joins(c->m, c->h + j * width, together, width, y->stream_mid, y->gain_back_mlp, y->each_back_mlp, y->floor_back_mlp);
        if (mine) for (int64_t i = 0; i < width; i++) mine[3 * width + i] = c->h[j * width + i];
    }
}
/* The step, for the ``count`` positions of a pass, what its three readings give being there already
   (``before_mlp``): the dense half as a dense layer's; then the router, the choices, and the experts each over
   the positions that chose it, as a mixture's. */
static void beside_step(pass_t *c, int64_t count) {
    const model_t *m = c->m;
    const layer_t *y = c->y;
    const beside_t *b = y->beside;
    const int64_t chosen = b->chosen;
    given_t g = given(c, c->big, c->widest, c->more, c->widest);
    TIMED(2, product2(m, &y->gate, &y->up, &g));
    c->needs = needs_of(m, &y->down, 0, count);
    each_position(c, count, curve_all);
    g = given(c, c->big, c->widest, 0, 0);
    TIMED(3, product2(m, &y->down, 0, &g));
    each_position(c, count, beside_dense);
    each_position(c, count, beside_routed);
    int32_t *picked = malloc(sizeof(int32_t) * (size_t)(count * chosen));
    int32_t *starts = calloc((size_t)(b->count + 1), sizeof(int32_t));
    int64_t *weight = malloc(sizeof(int64_t) * (size_t)(count * chosen));
    for (int64_t j = 0; j < count; j++) {
        const int64_t *scores = c->big + j * c->widest;
        choose(scores, b->count, chosen, picked + j * chosen);
        softmax_of_chosen(m, scores, b->count, picked + j * chosen, chosen, b->fine, weight + j * chosen);
        for (int64_t s = 0; s < chosen; s++) starts[picked[j * chosen + s] + 1]++;
    }
    c->chosen = chosen;
    layer_t as = *y;  /* the layer, with the experts' curve where the dense step's is (a position's inner values are on a grid of its own in both) */
    as.curve = b->curve;
    const chosen_t whose = {.c = c, .experts = b->experts, .x = c->read, .as = &as, .down_by = b->down_by, .most = b->most, .weight = weight};
    experts_over(c, count, b->count, chosen, picked, starts, &whose);
    each_position(c, count, beside_joins);
    free(picked); free(starts); free(weight);
}

static void before_scores(const pass_t *c, int64_t part, int64_t parts) {  /* here position j is the j-th of those whose scores are wanted */
    const model_t *m = c->m;
    (void)part; (void)parts;
    POSITIONS(c, j) {
        reading(m, c->h + (c->from + j) * m->width, m->width, read_last(m), c->x + j * m->width);
        narrowed(c, c->x, j, m->width);
    }
}

int64_t read_part(const model_t *m, state_t *s, int64_t first, int64_t last, const int64_t *tokens, const int32_t *hidden, int64_t count, int64_t from,
               int32_t *scores, int64_t *best, int64_t *seen, int32_t *out);

/* ``count`` tokens through every layer, after whatever the job has read already. The positions from ``from``
   on (counted within these tokens) get scores: ``best`` gets the best-scoring token of each, and ``scores``,
   if given, vocab numbers for each. ``seen``, if given, gets what the reference notes, for each position and
   then each layer: width * 6 numbers (x_attn, q, q turned, mixed, stream after attention, x_mlp), then inner
   (the gate's outs), then the stream. Gives 0, or -1 having changed nothing if there is no room or a token is
   not one. */
int64_t read_tokens(const model_t *m, state_t *s, const int64_t *tokens, int64_t count, int64_t from, int32_t *scores, int64_t *best, int64_t *seen) {
    return read_part(m, s, 0, m->layers, tokens, 0, count, from, scores, best, seen, 0);
}

/* Each position's scores from its sums against the table, and the token that scores best (the first, of several
   that score alike): a position at a time, since a pass of several jobs wants it of every one of them. */
static void best_scoring(const pass_t *c, int64_t part, int64_t parts) {
    const int64_t vocab = c->m->vocab;
    (void)part; (void)parts;
    POSITIONS(c, j) {
        const int64_t *restrict mine = c->sums + j * vocab;
        int32_t *restrict given = c->scores ? c->scores + j * vocab : 0;  /* asked once, not at every token of the table */
        int64_t top = clamp(mine[0], STREAM);
        int64_t first = 0;
        if (given)
            for (int64_t i = 0; i < vocab; i++) {
                const int64_t score = clamp(mine[i], STREAM);
                given[i] = (int32_t)score;
                if (score > top) { top = score; first = i; }
            }
        else
            for (int64_t i = 0; i < vocab; i++) {
                const int64_t score = clamp(mine[i], STREAM);
                if (score > top) { top = score; first = i; }
            }
        c->best[j] = first;
    }
}

/* What a pass does, whoever its positions are of: ``count`` positions of the job whose memory is ``s``, one
   after another; or, if ``each`` is given, one position of each of ``count`` jobs. */
static int64_t pass_through(const model_t *m, state_t *s, state_t **each, int64_t first, int64_t last, const int64_t *tokens, const int32_t *hidden,
                            int64_t count, int64_t from, int32_t *scores, int64_t *best, int64_t *seen, int32_t *out, const int16_t *rows, int32_t *left);

/* The same for a part of the model: layers ``first`` up to (not including) ``last``. What comes in is ``tokens``
   (only where the part starts the model) or ``hidden``, the stream as the part before left it (count x width).
   What goes out is the stream, into ``out`` if that is given, or else scores as above (only where the part ends
   the model). The job's memory ``s`` is this part's own, with room for last - first layers. Gives 0, or -1
   having changed nothing if what was asked cannot be. */
int64_t read_part(const model_t *m, state_t *s, int64_t first, int64_t last, const int64_t *tokens, const int32_t *hidden, int64_t count, int64_t from,
               int32_t *scores, int64_t *best, int64_t *seen, int32_t *out) {
    return pass_through(m, s, 0, first, last, tokens, hidden, count, from, scores, best, seen, out, 0, 0);
}
/* The same for a part with the layer a table is read before: ``rows``, what each position reads from it (count x
   the table's width; whoever calls finds and reads them). Such a part is refused without them, and any other with. */
int64_t read_part_with(const model_t *m, state_t *s, int64_t first, int64_t last, const int64_t *tokens, const int32_t *hidden, int64_t count, int64_t from,
                    int32_t *scores, int64_t *best, int64_t *seen, int32_t *out, const int16_t *rows) {
    return pass_through(m, s, 0, first, last, tokens, hidden, count, from, scores, best, seen, out, rows, 0);
}
/* The same for a part that ends the model, with the stream as its last layer left it besides the scores
   (``left``, count x width): what a layer the model carries for guessing at tokens to come reads (``enter``). */
int64_t read_part_leaving(const model_t *m, state_t *s, int64_t first, int64_t last, const int64_t *tokens, const int32_t *hidden, int64_t count, int64_t from,
                       int32_t *scores, int64_t *best, int64_t *seen, const int16_t *rows, int32_t *left) {
    return pass_through(m, s, 0, first, last, tokens, hidden, count, from, scores, best, seen, 0, rows, left);
}

/* One more token for each of several jobs, in one pass through the whole model: job j, whose memory is
   ``each[j]``, reads ``tokens[j]`` after whatever it has read. ``best[j]`` gets the token that scores best after
   it, and ``scores``, if given, vocab numbers for each job. What a job is given is what it would be given in a
   pass of its own, to the bit: the jobs share the pass's sums, which is most of what a pass costs, and each
   still looks back over its own text only. Gives 0, or -1 having changed nothing for any of them if one has no
   room, a token is not one, or a job is there twice.
   ``left``, if given: each job's stream as the last layer left it (count x width), as ``read_part_leaving`` gives it. */
int64_t step_together_leaving(const model_t *m, state_t **each, const int64_t *tokens, int64_t count, int32_t *scores, int64_t *best, const int16_t *rows,
                              int32_t *left) {
    if (count < 1) return -1;
    for (int64_t j = 0; j < count; j++) {
        if (!each[j] || each[j]->read + 1 > each[j]->room || each[j]->read + 1 > m->positions) return -1;
        for (int64_t i = 0; i < j; i++) if (each[i] == each[j]) return -1;
    }
    return pass_through(m, 0, each, 0, m->layers, tokens, 0, count, 0, scores, best, 0, 0, rows, left);
}
int64_t step_together_with(const model_t *m, state_t **each, const int64_t *tokens, int64_t count, int32_t *scores, int64_t *best, const int16_t *rows) {
    return step_together_leaving(m, each, tokens, count, scores, best, rows, 0);
}
int64_t step_together(const model_t *m, state_t **each, const int64_t *tokens, int64_t count, int32_t *scores, int64_t *best) {
    return step_together_with(m, each, tokens, count, scores, best, 0);
}

/* -- what is read from a table by the tokens (``table_t``) ------------------------------------------------- */

/* The root of a whole number, with its sign: of 2^-2k it gives the root to 2^-k. Of the top 22 bits of what is
   under the root (an even number of bits dropped, half as many put back), set right by comparing: exact where the
   number has 22 bits or fewer. The reference's ``signed_root``. */
static inline int64_t signed_root(int64_t n) {
    const int64_t size = n < 0 ? -n : n;
    int dropped = 0;  /* pairs of bits */
    while (dropped < 20 && size >= ((int64_t)1 << (22 + 2 * dropped))) dropped++;
    const int64_t cut = size >> (2 * dropped);
    int64_t root = (int64_t)sqrt((double)cut);
    while (root * root > cut) root--;
    while ((root + 1) * (root + 1) <= cut) root++;
    return n < 0 ? -(root << dropped) : root << dropped;
}
int64_t signed_root_alone(int64_t n) { return signed_root(n); }  /* for setting it against the reference's */

/* How many positions back the last sums reach. */
static inline int64_t table_reach(const table_t *x) { return (x->taps - 1) * x->apart; }
/* What position j added, brought to length one, ``back`` positions before it: this pass's own where the pass has
   that position, else what the job remembers of its last ones (nothing, before its text). */
static inline const int16_t *table_before(const pass_t *c, int64_t j, int64_t back) {
    const int64_t all = stream_width(c->m);
    if (!back || (!c->each && j >= back)) return c->again + (j - back) * all;
    return whose(c, j)->table_tail + (table_reach(c->m->table) - back + (c->each ? 0 : j)) * all;
}
static void table_narrowed(const pass_t *c, int64_t part, int64_t parts) {
    (void)part; (void)parts;
    POSITIONS(c, j) narrowed(c, c->rows, j, c->m->table->wide);
}
/* Each stream's share of the value, by its key; what that adds to the stream; and that brought to length one again. */
static void table_shared(const pass_t *c, int64_t part, int64_t parts) {
    const model_t *m = c->m;
    const table_t *x = m->table;
    const int64_t width = m->width, all = stream_width(m);
    (void)part; (void)parts;
    POSITIONS(c, j) {
        const int64_t *keys = c->big + j * c->widest, *value = c->more + j * c->widest;
        const int32_t *h = c->h + j * all;
        int16_t *added = c->added + j * all, *again = c->again + j * all;
        int32_t row[width];
        int16_t key[width], asked[width];
        for (int64_t s = 0; s < m->streams; s++) {
            for (int64_t i = 0; i < width; i++) row[i] = (int32_t)clamp(keys[s * width + i], TOP);
            norm(row, width, x->gain_key + s * width, x->bare[0], x->by[0], key, x->floor[0][0] ? x->floor[0] : 0);
            norm(h + s * width, width, x->gain_asked + s * width, x->bare[1], x->by[1], asked, x->floor[1][0] ? x->floor[1] : 0);
            int64_t told = 0;
            for (int64_t i = 0; i < width; i++) told += (int64_t)key[i] * asked[i];
            const int64_t share = m->sigmoid[clamp(signed_root(shift(told * x->root, x->told)), TOP) + TOP];
            for (int64_t i = 0; i < width; i++) {
                row[i] = (int32_t)clamp(shift(share * clamp(value[i], TOP), x->added), TOP);
                added[s * width + i] = (int16_t)row[i];
            }
            norm(row, width, x->gain_again + s * width, x->bare[2], x->by[2], again + s * width, x->floor[2][0] ? x->floor[2] : 0);
        }
    }
}
/* Each number of what was added summed with the same number of the positions before it, through the curve; that
   and what was added, onto the stream. */
static void table_joined(const pass_t *c, int64_t part, int64_t parts) {
    const model_t *m = c->m;
    const table_t *x = m->table;
    const int64_t all = stream_width(m), taps = x->taps;
    (void)part; (void)parts;
    POSITIONS(c, j) {
        int32_t *h = c->h + j * all;
        const int16_t *added = c->added + j * all;
        const int16_t *at[taps];
        for (int64_t t = 0; t < taps; t++) at[t] = table_before(c, j, (taps - 1 - t) * x->apart);
        for (int64_t col = 0; col < all; col++) {
            const int8_t *w = x->taps_w + col * taps;
            int64_t sum = 0;
            for (int64_t t = 0; t < taps; t++) sum += (int64_t)at[t][col] * w[t];
            const int64_t summed = clamp(shift(sum, x->by_taps[col]), TOP), curved = shift(times_sigmoid(m, summed, x->to_table), 16);
            h[col] = (int32_t)clamp(h[col] + shift(added[col], x->to_stream[0]) + shift(curved, x->to_stream[1]), STREAM);
        }
    }
}
/* What the jobs remember of it for their next pass: the last positions' additions brought to length one. */
static void table_remembers(const pass_t *c) {
    const int64_t all = stream_width(c->m), before = table_reach(c->m->table);
    for (int64_t job = 0; job < (c->each ? c->n : 1); job++) {
        int16_t *tail = (c->each ? c->each[job] : c->s)->table_tail;
        const int16_t *mine = c->again + (c->each ? job : 0) * all;
        const int64_t more = c->each ? 1 : c->n;  /* positions of this job in the pass */
        if (more >= before) memcpy(tail, mine + (more - before) * all, sizeof(int16_t) * before * all);
        else {
            memmove(tail, tail + more * all, sizeof(int16_t) * (before - more) * all);
            memcpy(tail + (before - more) * all, mine, sizeof(int16_t) * more * all);
        }
    }
}
/* The table's step for the ``count`` positions of a pass, their rows given: the streams with what it adds. */
static void table_step(pass_t *c, int64_t count) {
    const model_t *m = c->m;
    const table_t *x = m->table;
    c->needs = needs_of(m, &x->key, &x->value, count);
    each_position(c, count, table_narrowed);
    const given_t g = given(c, c->big, c->widest, c->more, c->widest);
    TIMED(8, product2(m, &x->key, &x->value, &g));
    each_position(c, count, table_shared);
    each_position(c, count, table_joined);
    table_remembers(c);
}

/* -- what mixes a layer's positions ------------------------------------------------------------------------
   A layer's first half: the stream normalised, the positions mixed, and the sums of the product that leaves the
   step put in ``c->big`` (position j's from j * widest), for whoever calls to add to the stream. One function to
   a kind of layer; ``looked``: the positions looked back over, all told. */
typedef void (*mixes_fn)(pass_t *c, int64_t count, int64_t looked);

/* -- what a layer that keeps its last positions only has rows for ----------------------------------------------
   Such a layer has rows for the positions it looks at and some to spare, and a position's keys and values are
   written over those of the position as many rows before it. Nothing a position still looks at may be written
   over before it has looked: a pass of no more positions than the rows to spare, and one more, writes them where
   they belong and looks. A longer pass has the layer's keys and values lie apart while it looks (the positions
   before the pass that its first position looks at, then its own, a row each), and its last ones are written
   into the rows after. Either way each position looks at the same keys and values as where every one is kept. */
/* The rows of a job's layer are about to hold ``count`` positions from ``at`` on: the earliest it then still has. */
static inline void kept_through(state_t *s, int64_t slot, int64_t at, int64_t count) {
    if (!at) s->oldest[slot] = 0;  /* (the text starts again: what the rows held is no position of it) */
    if (at + count - s->rows[slot] > s->oldest[slot]) s->oldest[slot] = at + count - s->rows[slot];
}
/* A layer's keys and values from position ``from`` up to ``to``, between the rows of a job (``in``: into them) and
   rows that hold them one after another from position ``first`` on. */
static void kept_moved(const state_t *s, int64_t slot, int64_t kv_width, int16_t *keys, int16_t *values, int64_t first, int64_t from, int64_t to, int in) {
    const int64_t rows = s->rows[slot];
    for (int64_t at = from; at < to; ) {
        const int64_t row = at % rows, run = to - at < rows - row ? to - at : rows - row;
        int16_t *ours[2] = {keys_of(s, slot) + row * kv_width, values_of(s, slot) + row * kv_width};
        int16_t *theirs[2] = {keys + (at - first) * kv_width, values + (at - first) * kv_width};
        for (int i = 0; i < 2; i++) memcpy(in ? ours[i] : theirs[i], in ? theirs[i] : ours[i], sizeof(int16_t) * (size_t)(run * kv_width));
        at += run;
    }
}
/* Whether a pass of ``count`` positions from ``at`` on is more than a layer of ``rows`` rows that looks at its last
   ``window`` positions writes where they belong before it looks. */
static inline int lies_apart(int64_t window, int64_t rows, int64_t at, int64_t count) {
    return window && at + count > rows && count > rows - window + 1;
}
static void kept_ready(pass_t *c, int64_t count) {
    const layer_t *y = c->y;
    c->apart_keys = c->apart_values = 0;
    if (c->each) {  /* one position of each job: the row it is written in is of a position it does not look at */
        for (int64_t j = 0; j < count; j++) kept_through(c->each[j], c->slot, c->where[j], 1);
        return;
    }
    state_t *s = c->s;
    const int64_t at = c->at0, kv_width = kept_width(y);
    if (!lies_apart(y->window, s->rows[c->slot], at, count)) { kept_through(s, c->slot, at, count); return; }
    const int64_t carried = at < y->window - 1 ? at : y->window - 1;  /* the positions before the pass that its first looks at */
    c->apart_from = at - carried; c->apart_rows = carried + count;
    c->apart_keys = c->lent; c->apart_values = c->lent + c->apart_rows * kv_width;
    kept_moved(s, c->slot, kv_width, c->apart_keys, c->apart_values, c->apart_from, c->apart_from, at, 0);
}
static void kept_settled(pass_t *c, int64_t count) {
    if (!c->apart_keys) return;
    state_t *s = c->s;
    const int64_t to = c->at0 + count, rows = s->rows[c->slot];
    kept_through(s, c->slot, c->at0, count);
    kept_moved(s, c->slot, kept_width(c->y), c->apart_keys, c->apart_values, c->apart_from, count < rows ? c->at0 : to - rows, to, 1);
    c->apart_keys = c->apart_values = 0;
}
/* Whether what a job remembers lets it read ``count`` positions from ``at`` on through layers ``first`` to ``last``:
   each layer that looks back has a row for every position it is to keep, and still has the earliest that
   position ``at`` looks at. */
static inline int looks_back(const layer_t *y);
static int goes_on(const model_t *m, const state_t *s, int64_t first, int64_t last, int64_t at, int64_t count) {
    int64_t slot = 0;
    for (int64_t l = first; l < last; l++) {
        const layer_t *y = &m->layer[l];
        if (!looks_back(y)) continue;
        const int64_t rows = s->rows[slot], window = y->window;
        if ((!window || rows < window) && at + count > rows) return 0;  /* (it keeps every position, or cannot keep those it looks at) */
        if (at && s->oldest[slot] > (window && at + 1 > window ? at + 1 - window : 0)) return 0;
        slot++;
    }
    return 1;
}

/* A position's queries, keys and values of a layer of normalised attention, from their sums: each head's row of
   each over the root of its squares (and the layer's small number), a query and a key by their gains, each
   rounded once onto its grid; the queries and keys turned by the position; keys and values into what the job
   remembers. A value is the key's sum where the layer has no product for it. */
static void normed_all(const pass_t *c, int64_t part, int64_t parts) {
    const model_t *m = c->m;
    const layer_t *y = c->y;
    const int64_t width = m->width, across = heads_width(y), kv_width = kept_width(y), head = y->head;
    (void)part; (void)parts;
    POSITIONS(c, j) {
        const int64_t at = place_of(c, j);
        const kept_t kept = kept_of(c, whose(c, j));
        int16_t *keys = kept.keys + row_of(&kept, at) * kv_width, *values = kept.values + row_of(&kept, at) * kv_width;  /* (the position's own) */
        int64_t *q = c->big + j * c->widest, *k = c->more + j * c->widest, *v = y->v_from_k ? k : c->third + j * c->kept, *note = note_of(c, j);
        int64_t one[head];
        for (int64_t i = 0; i < across; i++) q[i] = clamp(q[i], TOP);
        for (int64_t hd = 0; hd < y->heads; hd++) once_over_root(q + hd * head, head, y->floor_q, 0, y->gain_q, 0, y->by_gain_q, TOP, q + hd * head);
        if (note) for (int64_t i = 0; i < across; i++) note[width + i] = q[i];
        turn(y, q, y->heads, at, c->q + j * across);
        if (note) for (int64_t i = 0; i < across; i++) note[width + across + i] = c->q[j * across + i];
        for (int64_t i = 0; i < kv_width; i++) k[i] = clamp(k[i], TOP);
        if (!y->v_from_k) for (int64_t i = 0; i < kv_width; i++) v[i] = clamp(v[i], TOP);
        if (values_over_root(y)) for (int64_t hd = 0; hd < y->kv_heads; hd++) {  /* (the values first: where they are the key's sums, before those are replaced) */
            once_over_root(v + hd * head, head, y->floor_v, 0, 0, 0, y->by_value, TOP, one);
            for (int64_t i = 0; i < head; i++) values[hd * head + i] = (int16_t)one[i];
        }
        else for (int64_t i = 0; i < kv_width; i++) values[i] = (int16_t)v[i];  /* (its sum, on its grid, cut off above) */
        for (int64_t hd = 0; hd < y->kv_heads; hd++) once_over_root(k + hd * head, head, y->floor_k, 0, y->gain_k, 0, y->by_gain_k, TOP, k + hd * head);
        turn(y, k, y->kv_heads, at, keys);
    }
}

/* A position's gate, from its sums beside the query's (``more``, before the key's sums take their place): cut off,
   and kept for when attention has given. */
static void gates_kept(const pass_t *c, int64_t part, int64_t parts) {
    const int64_t across = heads_width(c->y);
    (void)part; (void)parts;
    POSITIONS(c, j) {
        const int64_t *gate = c->more + j * c->widest;
        int16_t *let = c->let + j * across;
        int64_t *note = note_of(c, j);
        for (int64_t i = 0; i < across; i++) let[i] = (int16_t)clamp(gate[i], TOP);
        if (note) for (int64_t i = 0; i < across; i++) note[noted_of(c->m, c->y) - across + i] = let[i];
    }
}

/* Attention: every position's query against the keys of the positions the layer looks at. ``made``: what makes a
   position's queries, keys and values of their sums (the kinds of attention differ in that). A layer with a gate
   sums it beside the query, of the same values. */
static void attention_by(pass_t *c, int64_t count, int64_t looked, void (*made)(const pass_t *, int64_t, int64_t)) {
    const model_t *m = c->m;
    const layer_t *y = c->y;
    const int64_t width = m->width, widest = c->widest, kv_width = c->kept;
    const product_t *v = y->v_from_k ? 0 : &y->v;  /* (a layer whose values are its keys' sums has no product for them) */
    const product_t *let = lets(y) ? &y->let : 0;
    given_t g;
    c->choosing = 0;
    c->needs = needs_of(m, &y->q, let, count) | needs_of(m, &y->k, v, count);
    first_half_reads(c, count);
    g = given(c, c->big, widest, let ? c->more : 0, let ? widest : 0);
    TIMED(0, product2(m, &y->q, let, &g));
    if (let) each_position(c, count, gates_kept);
    g = given(c, c->more, widest, v ? c->third : 0, v ? kv_width : 0);
    TIMED(1, product2(m, &y->k, v, &g));
    each_position(c, count, made);
    c->needs = needs_of(m, &y->o, 0, count);
    /* By head up to half as many positions as threads. Timed again with the steps around it handed out, two
       models: against keeping a position's heads together, 2 to 4 jobs after 1000 tokens take 0.78 to 0.93 of
       the time, 5 and 6 the same, and 8 jobs by head take 1.03 to 1.11. */
    c->finish = 2 * count > m->threads;
    /* What it is handed out from: a key against a number of a query costs about 8 weights summed (its 16-bit
       products, and the values gathered), not 2 as this once said, which kept a job with under 200 tokens
       read on one thread in a model of 900 numbers a position. */
    TIMED(5, each_unit(c, count * y->heads, c->finish ? y->heads : 1, looked * width * 8, attend));
    if (!c->finish) each_position(c, count, after_attention);
    g = given(c, c->big, widest, 0, 0);
    TIMED(0, product2(m, &y->o, 0, &g));
}
/* As the first models have it: a query, a key and a value are their sums cut off, the first two turned. */
static void attention_mixes(pass_t *c, int64_t count, int64_t looked) { attention_by(c, count, looked, turn_all); }
/* With each head of each brought to length one (``normed_all``). */
static void normed_mixes(pass_t *c, int64_t count, int64_t looked) { attention_by(c, count, looked, normed_all); }

/* Attention with a gate. The query's and the gate's sums come first (``big`` and ``more``): each head's query is
   brought to length one, takes its gains and is turned; the gate is kept for when attention has given. */
static void gated_queries(const pass_t *c, int64_t part, int64_t parts) {
    const model_t *m = c->m;
    const layer_t *y = c->y;
    const int64_t width = m->width, across = heads_width(y), head = y->head;
    (void)part; (void)parts;
    POSITIONS(c, j) {
        int64_t *q = c->big + j * c->widest, *note = note_of(c, j);
        const int64_t *gate = c->more + j * c->widest;
        int16_t *let = c->let + j * across, *turned = c->q + j * across;
        for (int64_t i = 0; i < across; i++) q[i] = clamp(q[i], TOP);
        for (int64_t hd = 0; hd < y->heads; hd++) length_one(q + hd * head, head, y->gain_q, y->by_gain_q, turned + hd * head);
        for (int64_t i = 0; i < across; i++) q[i] = turned[i];
        if (note) for (int64_t i = 0; i < across; i++) note[width + i] = q[i];
        turn(y, q, y->heads, place_of(c, j), turned);
        if (note) for (int64_t i = 0; i < across; i++) note[width + across + i] = turned[i];
        for (int64_t i = 0; i < across; i++) let[i] = (int16_t)clamp(gate[i], TOP);
        if (note) for (int64_t i = 0; i < across; i++) note[noted_of(m, y) - across + i] = let[i];
    }
}
/* Then the key's and the value's (``more`` and ``third``): each head's key likewise, into what the job remembers. */
static void gated_keys(const pass_t *c, int64_t part, int64_t parts) {
    const model_t *m = c->m;
    const layer_t *y = c->y;
    const int64_t head = y->head, kv_width = kept_width(y);
    (void)part; (void)parts; (void)m;
    POSITIONS(c, j) {
        const int64_t at = place_of(c, j);
        const kept_t kept = kept_of(c, whose(c, j));
        int64_t *k = c->more + j * c->widest;
        const int64_t *v = c->third + j * c->kept;
        int16_t *mine = kept.keys + row_of(&kept, at) * kv_width, *values = kept.values + row_of(&kept, at) * kv_width;  /* (the position's own) */
        for (int64_t i = 0; i < kv_width; i++) k[i] = clamp(k[i], TOP);
        for (int64_t hd = 0; hd < y->kv_heads; hd++) length_one(k + hd * head, head, y->gain_k, y->by_gain_k, mine + hd * head);
        for (int64_t i = 0; i < kv_width; i++) k[i] = mine[i];
        turn(y, k, y->kv_heads, at, mine);
        for (int64_t i = 0; i < kv_width; i++) values[i] = (int16_t)clamp(v[i], TOP);
    }
}
/* -- choosing: attention that looks only at positions chosen for it ------------------------------------------
   The reference's ``Choosing``, in its own steps. Beside its query and key a position has a few small queries and
   one small key. The keys of every group of positions read whole are added up, brought to length one with gains
   and turned as the group's first position is: that is the group's key, kept with the job. A position scores a
   group by its queries' sums with the group's key, each counted as nothing where it is below nothing. While the
   groups read whole hold no more positions than the budget it looks at every position so far; past that at the
   best-scoring groups, as many as hold the budget (of equal scores the earlier), and at the positions of the
   group not yet whole. A position that makes a group whole scores it too, and may so not be among those it
   looks at: the original's own way. */
#define GROUPS_MOST ((int64_t)1 << 18)  /* groups a text has at most: a score is told from the next by more than this */
static inline int chooses(const model_t *m, const layer_t *y) { return m->budget > 0 && y->choose_q.outs > 0; }

/* A position's small queries, from their sums (``big``): each of length one, with gains, turned as the position is. */
static void small_queries(const pass_t *c, int64_t part, int64_t parts) {
    const model_t *m = c->m;
    const layer_t *y = c->y;
    const int64_t wide = m->small_wide, queries = m->small_queries;
    int16_t *unit = malloc(sizeof(int16_t) * wide);
    (void)part; (void)parts;
    POSITIONS(c, j) {
        int64_t *q = c->big + j * c->widest;
        for (int64_t h = 0; h < queries; h++) {
            int64_t *one = q + h * wide;
            for (int64_t i = 0; i < wide; i++) one[i] = clamp(one[i], TOP);
            length_one_of(one, wide, y->gain_cq, y->by_gain_cq, 1, unit);
            for (int64_t i = 0; i < wide; i++) one[i] = unit[i];
            turn_of(y, one, 1, wide, place_of(c, j), c->small_q + (j * queries + h) * wide);
        }
    }
    free(unit);
}
/* The small keys, from their sums (``more``), in the order of the positions: each joins the sum of its group, and
   the position that makes a group whole makes the group's key. (Not handed out to threads: a position later in
   the pass scores the groups made whole before it, and one job's positions go into one sum.) */
static void small_keys(const pass_t *c, int64_t count) {
    const model_t *m = c->m;
    const layer_t *y = c->y;
    const int64_t wide = m->small_wide, group = m->group;
    int16_t *unit = malloc(sizeof(int16_t) * wide);
    int64_t *whole = malloc(sizeof(int64_t) * wide);
    for (int64_t j = 0; j < count; j++) {
        state_t *s = whose(c, j);
        const int64_t at = place_of(c, j), *k = c->more + j * c->widest;
        int64_t *sum = s->filling + c->slot * wide;
        if (c->save && j == c->save_from) memcpy(c->save->filling + c->slot * wide, sum, sizeof(int64_t) * wide);
        if (at % group == 0) memset(sum, 0, sizeof(int64_t) * wide);  /* a group begins: nothing of it yet */
        for (int64_t i = 0; i < wide; i++) sum[i] += clamp(k[i], TOP);
        if (c->save && j >= c->save_from) for (int64_t i = 0; i < wide; i++) c->save->small[((j - c->save_from) * c->save_looking + c->slot) * wide + i] = clamp(k[i], TOP);
        if ((at + 1) % group) continue;
        length_one_of(sum, wide, y->gain_ck, y->by_gain_ck, 1, unit);
        for (int64_t i = 0; i < wide; i++) whole[i] = unit[i];
        turn_of(y, whole, 1, wide, at + 1 - group, s->chose + (c->slot * (s->room / group) + at / group) * wide);
    }
    free(unit); free(whole);
}
static int larger_first(const void *a, const void *b) { const int64_t x = *(const int64_t *)a, y = *(const int64_t *)b; return x < y ? 1 : x > y ? -1 : 0; }
/* The ``most`` largest of ``n`` whole numbers put first, the largest of them first: what sorting them all leaves
   there, without sorting the rest. A long text has many times as many groups as a position looks at, and the
   order of those it does not look at is nothing to it. (The numbers are parted about one of them until the
   ``most`` largest lie before the others; only those are then sorted.) */
static void largest_first(int64_t *v, int64_t n, int64_t most) {
    if (most > n) most = n;
    for (int64_t low = 0, high = n - 1; low < high;) {
        const int64_t a = v[low], b = v[low + (high - low) / 2], c = v[high];
        const int64_t about = a > b ? (b > c ? b : a > c ? c : a) : (a > c ? a : b > c ? c : b);  /* the middle one of three */
        int64_t i = low, j = high;
        while (i <= j) {
            while (v[i] > about) i++;
            while (v[j] < about) j--;
            if (i <= j) { const int64_t held = v[i]; v[i] = v[j]; v[j] = held; i++; j--; }
        }
        /* low..j are no smaller than ``about``, i..high no larger, and what lies between them is ``about`` */
        if (most <= j) high = j;  /* (j at most - 1: the first ``most`` are the largest already) */
        else if (most - 1 >= i) low = i;
        else break;
    }
    /* (the order among them changes no sum of what is looked at; they are sorted so that what a position looks
       at is listed as it always was) */
    qsort(v, (size_t)most, sizeof(int64_t), larger_first);
}
/* Which positions each position looks at. */
static void small_looks(const pass_t *c, int64_t part, int64_t parts) {
    const model_t *m = c->m;
    const layer_t *y = c->y;
    const int64_t wide = m->small_wide, queries = m->small_queries, group = m->group, taken = m->budget / group;
    int64_t most = 0;  /* the most groups any position scores */
    for (int64_t j = 0; j < c->n; j++) if ((place_of(c, j) + 1) / group > most) most = (place_of(c, j) + 1) / group;
    int64_t *order = malloc(sizeof(int64_t) * (most ? most : 1));
    (void)part; (void)parts;
    POSITIONS(c, j) {
        const state_t *s = whose(c, j);
        const int64_t at = place_of(c, j), whole = (at + 1) / group;  /* the groups whole once this position is read */
        if (whole * group <= m->budget) { c->looking[j] = -1; continue; }
        const int16_t *keys = s->chose + c->slot * (s->room / group) * wide, *q = c->small_q + j * queries * wide;
        /* One whole number a group: its score, and under that its number counted down. No two are alike, so
           the largest are the same groups however they are found. (A score is below 2^26.) */
        const double scoring = m->spent ? now() : 0;
        for (int64_t g = 0; g < whole; g++) {
            int64_t score = 0;
            for (int64_t h = 0; h < queries; h++) {
                const int64_t each = clamp(shift(sum16(q + h * wide, keys + g * wide, wide), y->by_choose), STREAM);
                if (each > 0) score += each;
            }
            order[g] = score * GROUPS_MOST + (GROUPS_MOST - 1 - g);
        }
        const double sorting = m->spent ? now() : 0;
        largest_first(order, whole, taken);
        if (m->spent) { const double sorted = now(); spent_more(m, 11, sorted - sorting); spent_more(m, 12, sorting - scoring); }
        int32_t *looks = c->looks + j * (m->budget + group);
        int64_t n = 0;
        for (int64_t i = 0; i < taken; i++) {
            const int64_t g = GROUPS_MOST - 1 - order[i] % GROUPS_MOST;
            for (int64_t t = 0; t < group; t++) looks[n++] = (int32_t)(g * group + t);
        }
        for (int64_t t = whole * group; t <= at; t++) looks[n++] = (int32_t)t;
        c->looking[j] = n;
    }
    free(order);
}

static void gated_mixes(pass_t *c, int64_t count, int64_t looked) {
    const model_t *m = c->m;
    const layer_t *y = c->y;
    const int64_t widest = c->widest, kv_width = c->kept;
    given_t g;
    c->choosing = chooses(m, y);
    c->needs = needs_of(m, &y->q, &y->let, count) | needs_of(m, &y->k, &y->v, count) | (c->choosing ? needs_of(m, &y->choose_q, &y->choose_k, count) : 0);
    first_half_reads(c, count);
    g = given(c, c->big, widest, c->more, widest);
    TIMED(0, product2(m, &y->q, &y->let, &g));
    each_position(c, count, gated_queries);
    g = given(c, c->more, widest, c->third, kv_width);
    TIMED(1, product2(m, &y->k, &y->v, &g));
    each_position(c, count, gated_keys);
    if (c->choosing) {  /* (of the same values as the queries and keys: before anything else is narrowed) */
        g = given(c, c->big, widest, c->more, widest);
        TIMED(1, product2(m, &y->choose_q, &y->choose_k, &g));
        each_position(c, count, small_queries);
        small_keys(c, count);
        TIMED(10, each_position(c, count, small_looks));
    }
    c->needs = needs_of(m, &y->o, 0, count);
    c->finish = 2 * count > m->threads;
    TIMED(5, each_unit(c, count * y->heads, c->finish ? y->heads : 1, looked * heads_width(y) * 8, attend));
    if (!c->finish) each_position(c, count, after_attention);
    g = given(c, c->big, widest, 0, 0);
    TIMED(0, product2(m, &y->o, 0, &g));
}

/* -- a layer that keeps a matrix ---------------------------------------------------------------------------
   Nothing is looked back over. A position's query, key and value are each summed with the same columns of the
   few positions before it and put through a curve; the query and the key are brought to length one; and each
   head of values has a matrix that the position fades, writes its value into along its key, and then reads
   along its query (``a_position_at_a_time`` in the reference, whose every rounding is in rounding.h). What is
   read is brought to length one, takes a gain and a gate, and goes into the product that leaves the step. */
#define SLOWEST (-45056)  /* the logarithms of a rate the table of what is kept goes from and to, in 2^-11: -22 and 4 */
#define FASTEST 8192

/* What position j's queries, keys and values were summed to ``back`` positions before it: this pass's own where
   the pass has that position, else what the job remembers of its last ones. */
static inline const int16_t *entered(const pass_t *c, int64_t j, int64_t back) {
    const int64_t ins = entering_width(c->m), before = c->m->taps - 1;
    if (!c->each && j >= back) return c->entering + (j - back) * ins;
    if (!back) return c->entering + j * ins;
    return whose(c, j)->tail + (c->slot * before + before - back + (c->each ? 0 : j)) * ins;
}
/* One column summed with the same column of the positions before it (``at``: the earliest first, its own last). */
static inline int64_t over_positions(const matrix_t *x, const int16_t *const *at, int64_t taps, int64_t col) {
    const int8_t *w = x->taps + col * taps;
    int64_t total = 0;
    for (int64_t t = 0; t < taps; t++) total += (int64_t)at[t][col] * w[t];
    return clamp(shift(total, x->by_taps[col]), STREAM);
}
/* A number times its sigmoid, the sigmoid read from the table by the number brought to the table's grid: of 2^16. */

/* The query's and the key's sums (``big`` and ``more``), then the value's and the gate's, as 16-bit numbers. */
static void matrix_keys_enter(const pass_t *c, int64_t part, int64_t parts) {
    const int64_t keys = keys_width(c->m), ins = entering_width(c->m);
    (void)part; (void)parts;
    POSITIONS(c, j) {
        const int64_t *q = c->big + j * c->widest, *k = c->more + j * c->widest;
        int16_t *mine = c->entering + j * ins;
        for (int64_t i = 0; i < keys; i++) { mine[i] = (int16_t)clamp(q[i], TOP); mine[keys + i] = (int16_t)clamp(k[i], TOP); }
    }
}
static void matrix_values_enter(const pass_t *c, int64_t part, int64_t parts) {
    const int64_t keys = keys_width(c->m), values = values_width(c->m), ins = entering_width(c->m);
    (void)part; (void)parts;
    POSITIONS(c, j) {
        const int64_t *v = c->big + j * c->widest, *z = c->more + j * c->widest;
        int16_t *mine = c->entering + j * ins + 2 * keys, *gate = c->let + j * values;
        for (int64_t i = 0; i < values; i++) { mine[i] = (int16_t)clamp(v[i], TOP); gate[i] = (int16_t)clamp(z[i], TOP); }
    }
}
/* What a position brings to the matrices: each head's query and key of length one, its values, and how much each
   head writes and keeps (their sums are in ``big`` and ``more``). */
static void matrix_before(const pass_t *c, int64_t part, int64_t parts) {
    const model_t *m = c->m;
    const matrix_t *x = c->y->matrix;
    const int64_t width = m->width, keys = keys_width(m), values = values_width(m), heads = m->value_heads, key_wide = m->key_wide, taps = m->taps;
    (void)part; (void)parts;
    POSITIONS(c, j) {
        int64_t *note = note_of(c, j);
        const int16_t *at[taps];
        int64_t row[key_wide];
        for (int64_t t = 0; t < taps; t++) at[t] = entered(c, j, taps - 1 - t);
        for (int which = 0; which < 2; which++) {  /* the queries, then the keys */
            int16_t *unit = (which ? c->unit_k : c->unit_q) + j * keys;
            for (int64_t hd = 0; hd < m->key_heads; hd++) {
                for (int64_t i = 0; i < key_wide; i++)
                    row[i] = shift(times_sigmoid(m, over_positions(x, at, taps, which * keys + hd * key_wide + i), x->to_table[which]), 16);
                const unit_t u = to_length_one(row, key_wide, 0, 0);
                for (int64_t i = 0; i < key_wide; i++) unit[hd * key_wide + i] = (int16_t)of_length_one(u, row[i]);
            }
            if (note) for (int64_t i = 0; i < keys; i++) note[width + which * keys + i] = unit[i];
        }
        int32_t *value = c->value + j * values, *written = c->written + j * heads;
        int64_t *keeps = c->keeps + j * heads;
        for (int64_t i = 0; i < values; i++)
            value[i] = (int32_t)clamp(shift(times_sigmoid(m, over_positions(x, at, taps, 2 * keys + i), x->to_table[2]), x->by_value), STREAM);
        const int64_t *write = c->big + j * c->widest, *fade = c->more + j * c->widest;
        for (int64_t hd = 0; hd < heads; hd++) {
            written[hd] = m->sigmoid[clamp(write[hd], TOP) + TOP];
            int64_t rate = (int64_t)m->soft[clamp(fade[hd], TOP) + TOP] + x->rate[hd];
            rate = rate < SLOWEST ? SLOWEST : (rate > FASTEST ? FASTEST : rate);
            keeps[hd] = m->keep[rate - SLOWEST];
        }
        if (note) {
            note += width + 2 * keys;
            for (int64_t i = 0; i < values; i++) note[i] = value[i];
            for (int64_t hd = 0; hd < heads; hd++) { note[values + hd] = written[hd]; note[values + heads + hd] = keeps[hd]; }
        }
    }
}

/* One position of one head: its matrix (a value's column after another, a key's width of numbers each), its share
   and how coarse it stands, changed; and what the position reads of it. The steps and their order are the
   reference's (``a_position_at_a_time``); what each rounds to is in rounding.h, by these numbers.

   Written so that a compiler makes vector instructions of the loops without being told which: the numbers a
   product takes are 32-bit (a key's, a query's, the matrix's), so a sum is of 32-bit by 32-bit products in 64
   bits; and where the matrix allows (``takes_narrow``: nearly always) what is written goes in as two 32-bit
   parts, with nothing wider than 32 bits in the loop that changes the matrix. Timed on an M4, one head of 128
   by 128: 13.5 microseconds a position with every number 64-bit and the matrix a key's row after another, 3.3
   so (experiments/matrix_step.py). */
static void matrix_position(int32_t *kept, int64_t *share_of, int64_t *coarser_of, const int16_t *k, const int16_t *q, const int32_t *v,
                            int64_t written, int64_t keeps, int64_t finer_read, int64_t key_wide, int64_t wide, int64_t *read) {
    const int64_t all = key_wide * wide;
    int64_t share = *share_of, coarser = *coarser_of, largest = 0;
    int64_t sums[wide], stored[wide];
    /* 1 */
    uint32_t most = 0;  /* (the size of the least 32-bit number fits unsigned) */
    for (int64_t i = 0; i < all; i++) { const uint32_t n = kept[i] < 0 ? 0u - (uint32_t)kept[i] : (uint32_t)kept[i]; if (n > most) most = n; }
    largest = most;
    const int64_t once = halved_before(largest, coarser);
    if (once || largest > matrix_room()) {  /* (else there is nothing to halve or to cut off) */
        for (int64_t i = 0; i < all; i++) kept[i] = (int32_t)clamp(halved(kept[i], once), matrix_room());
        coarser += once;
    }
    /* 2 */
    share = share_after(share, keeps);
    const int64_t finer = made_finer(share, coarser);
    share *= (int64_t)1 << finer; coarser -= finer;
    if (share <= all_of_it() / 2) {
        for (int64_t i = 0; i < all; i++) kept[i] = (int32_t)faded(kept[i], share);
        share = all_of_it();
    }
    /* 3 and 4 */
    int32_t keys[key_wide], queries[key_wide];
    for (int64_t i = 0; i < key_wide; i++) { keys[i] = k[i]; queries[i] = q[i]; }
    for (int64_t j = 0; j < wide; j++) {
        const int32_t *restrict column = kept + j * key_wide;
        int64_t total = 0;
        for (int64_t i = 0; i < key_wide; i++) total += (int64_t)column[i] * keys[i];
        sums[j] = total;
    }
    largest = 0;
    for (int64_t j = 0; j < wide; j++) {
        stored[j] = written_for(v[j], given_for_key(sums[j], coarser, share), written, share);
        const int64_t n = stored[j] < 0 ? -stored[j] : stored[j];
        if (n > largest) largest = n;
    }
    const int64_t room = halved_for(largest, coarser);
    if (room) for (int64_t i = 0; i < all; i++) kept[i] = (int32_t)halved(kept[i], room);
    coarser += room;
    /* 5 and 6 */
    const int narrow = (int)takes_narrow(largest, coarser), by = (int)(13 + coarser);
    for (int64_t j = 0; j < wide; j++) {
        int32_t *restrict column = kept + j * key_wide;
        int64_t total = 0;
        if (narrow) {
            const int32_t high = (int32_t)(stored[j] >> by), low = (int32_t)(stored[j] - high * ((int64_t)1 << by));
            for (int64_t i = 0; i < key_wide; i++) {
                column[i] = taken_narrow(column[i], keys[i], high, low, by);
                total += (int64_t)column[i] * queries[i];
            }
        } else
            for (int64_t i = 0; i < key_wide; i++) {
                column[i] = (int32_t)taken(column[i], keys[i], stored[j], coarser);
                total += (int64_t)column[i] * queries[i];
            }
        sums[j] = total;
    }
    for (int64_t j = 0; j < wide; j++) read[j] = read_of(sums[j], coarser, finer_read, share);
    *share_of = share; *coarser_of = coarser;
}
/* A head's matrix on its own, for setting it against the reference's with numbers no text brings: ``count``
   positions of one head, its matrix, share and coarseness as they stand and as the positions leave them. */
void matrix_alone(int32_t *kept, int64_t *share, int64_t *coarser, const int16_t *k, const int16_t *q, const int32_t *v, const int32_t *written, const int64_t *keeps,
                  int64_t count, int64_t finer_read, int64_t key_wide, int64_t wide, int64_t *read) {
    for (int64_t at = 0; at < count; at++)
        matrix_position(kept, share, coarser, k + at * key_wide, q + at * key_wide, v + at * wide, written[at], keeps[at], finer_read, key_wide, wide, read + at * wide);
}

/* Every head's matrix through the pass's positions. A unit is one head of one job: the positions of a job go
   through a head's matrix in order, and what one head does touches no other's. What is read goes where sums do
   (``big``: position j's from j * widest). */
static void matrix_heads(const pass_t *c, int64_t part, int64_t parts) {
    const model_t *m = c->m;
    const matrix_t *x = c->y->matrix;
    const int64_t keys = keys_width(m), values = values_width(m), heads = m->value_heads, key_wide = m->key_wide, wide = m->wide;
    const int64_t to_a_key = heads / m->key_heads, units = (c->each ? c->n : 1) * heads;
    (void)part; (void)parts;
    for (int64_t first; (first = atomic_fetch_add(c->next, c->some)) < units; )
        for (int64_t unit = first; unit < first + c->some && unit < units; unit++) {
            const int64_t job = unit / heads, hd = unit % heads, of_key = (hd / to_a_key) * key_wide;
            state_t *s = c->each ? c->each[job] : c->s;
            int32_t *kept = s->matrix + (c->slot * heads + hd) * key_wide * wide;
            int64_t *share = s->share + c->slot * heads + hd, *coarser = s->coarser + c->slot * heads + hd;
            for (int64_t j = c->each ? job : 0; j < (c->each ? job + 1 : c->n); j++) {
                if (c->save && j == c->save_from) {  /* as it stood before the first position that may be given back */
                    memcpy(c->save->matrix + (c->slot * heads + hd) * key_wide * wide, kept, sizeof(int32_t) * key_wide * wide);
                    c->save->share[c->slot * heads + hd] = *share; c->save->coarser[c->slot * heads + hd] = *coarser;
                }
                matrix_position(kept, share, coarser, c->unit_k + j * keys + of_key, c->unit_q + j * keys + of_key, c->value + j * values + hd * wide,
                                c->written[j * heads + hd], c->keeps[j * heads + hd], x->finer_read, key_wide, wide, c->big + j * c->widest + hd * wide);
            }
        }
}
/* What each job's last positions were summed to, for the positions that come after them: written once every
   position of the pass has read what stood there. */
static void matrix_remembers(const pass_t *c) {
    const int64_t ins = entering_width(c->m), before = c->m->taps - 1;
    for (int64_t job = 0; job < (c->each ? c->n : 1); job++) {
        int16_t *tail = (c->each ? c->each[job] : c->s)->tail + c->slot * before * ins;
        const int16_t *mine = c->entering + (c->each ? job : 0) * ins;
        const int64_t more = c->each ? 1 : c->n;  /* positions of this job in the pass */
        if (more >= before) memcpy(tail, mine + (more - before) * ins, sizeof(int16_t) * before * ins);
        else {
            memmove(tail, tail + more * ins, sizeof(int16_t) * (before - more) * ins);
            memcpy(tail + (before - more) * ins, mine, sizeof(int16_t) * more * ins);
        }
    }
}
/* What a position read, each head's row brought to length one (with the number the model adds under the root),
   times its gain and the gate past its curve: what the product that leaves the step takes. */
static void matrix_after(const pass_t *c, int64_t part, int64_t parts) {
    const model_t *m = c->m;
    const matrix_t *x = c->y->matrix;
    const int64_t width = m->width, keys = keys_width(m), values = values_width(m), heads = m->value_heads, wide = m->wide;
    (void)part; (void)parts;
    POSITIONS(c, j) {
        const int64_t *read = c->big + j * c->widest;
        const int16_t *gate = c->let + j * values;
        int16_t *mixed = c->mixed + j * values;
        for (int64_t place = 0; place < heads; place++) {  /* (the heads in the order the last product takes them) */
            const int64_t hd = head_at(m, place);
            const unit_t u = to_length_one(read + hd * wide, wide, x->floor, 1);
            for (int64_t i = 0; i < wide; i++) {
                const int64_t at = hd * wide + i, curved = x->gate_alone ? m->sigmoid[gate[at] + TOP] : shift(times_sigmoid(m, gate[at], x->gate_to_table), 16);
                mixed[place * wide + i] = (int16_t)clamp(shift(of_length_one(u, read[at]) * x->gain[i] * curved, x->by_given), TOP);
            }
        }
        int64_t *note = note_of(c, j);
        if (note) {
            note += width + 2 * keys + values + 2 * heads;
            for (int64_t i = 0; i < values; i++) { note[i] = read[i]; note[values + i] = gate[i]; note[2 * values + i] = mixed[i]; }
        }
        narrowed(c, c->mixed, j, values);
    }
}
static void matrix_mixes(pass_t *c, int64_t count, int64_t looked) {
    const model_t *m = c->m;
    const layer_t *y = c->y;
    const matrix_t *x = y->matrix;
    const int64_t widest = c->widest, heads = m->value_heads;
    given_t g;
    (void)looked;
    c->needs = needs_of(m, &y->q, &y->k, count) | needs_of(m, &y->v, &x->z, count) | needs_of(m, &x->write, &x->fade, count);
    first_half_reads(c, count);
    g = given(c, c->big, widest, c->more, widest);
    TIMED(0, product2(m, &y->q, &y->k, &g));
    each_position(c, count, matrix_keys_enter);
    TIMED(1, product2(m, &y->v, &x->z, &g));
    each_position(c, count, matrix_values_enter);
    TIMED(1, product2(m, &x->write, &x->fade, &g));
    each_position(c, count, matrix_before);
    /* what a head's matrix costs a position: its numbers gone over three times, each about a weight summed */
    TIMED(9, each_unit(c, (c->each ? count : 1) * heads, 1, count * heads * m->key_wide * m->wide * 3, matrix_heads));
    matrix_remembers(c);
    c->needs = needs_of(m, &y->o, 0, count);
    each_position(c, count, matrix_after);
    g = given(c, c->big, widest, 0, 0);
    TIMED(0, product2(m, &y->o, 0, &g));
}

/* How a layer mixes its positions: by its kind's number. */
static const mixes_fn mixes[] = {attention_mixes, gated_mixes, matrix_mixes, normed_mixes, normed_mixes};  /* (the last two differ in what ``lets`` and ``values_over_root`` say) */
int64_t kinds_known(void) { return (int64_t)(sizeof(mixes) / sizeof(mixes[0])); }  /* for whoever loads a model to refuse a layer of a kind this build has not */
static inline int looks_back(const layer_t *y) { return y->kind != MATRIX; }

/* The last positions a job remembers of one job's own, each a row of ``width`` numbers: as they stood (``tail``,
   ``before`` rows, the earliest first), with ``more`` positions after them (``mine``: theirs, every ``step`` numbers). */
static void tail_after(int16_t *tail, const int16_t *mine, int64_t step, int64_t more, int64_t before, int64_t width) {
    const int64_t stay = more < before ? before - more : 0;
    if (stay) memmove(tail, tail + more * width, sizeof(int16_t) * stay * width);
    for (int64_t t = stay; t < before; t++) memcpy(tail + t * width, mine + (more - before + t) * step, sizeof(int16_t) * width);
}

/* A job that has read nothing starts with matrices of nothing, each counting whole, and nothing before its first position. */
static void matrices_start(const model_t *m, state_t *s, int64_t layers) {
    const int64_t heads = layers * m->value_heads;
    memset(s->matrix, 0, sizeof(int32_t) * heads * m->key_wide * m->wide);
    for (int64_t i = 0; i < heads; i++) { s->share[i] = all_of_it(); s->coarser[i] = 0; }
    memset(s->tail, 0, sizeof(int16_t) * layers * (m->taps - 1) * entering_width(m));
}

/* Whether a layer's products are of the sizes its steps take them to be of: what a step gives lies in room made by the
   model's own sizes, and a product writes as many sums as it has rows. Who reads the file sees to it (sizes.py); here it is
   seen once more, by what reached this side. Without a mixture's experts, of which there are too many for every pass. */
static inline int is_of(const product_t *p, int64_t outs, int64_t cols) { return p->outs == outs && p->cols == cols; }
static int step_fits(const product_t *gate, const product_t *up, const product_t *down, int64_t width) {
    return gate->outs > 0 && is_of(gate, gate->outs, width) && is_of(up, gate->outs, width) && is_of(down, width, gate->outs);
}
static int layer_fits(const model_t *m, int64_t l) {
    const layer_t *y = &m->layer[l];
    const int64_t width = m->width, all = stream_width(m);
    if (y->kind == MATRIX) {
        const matrix_t *x = y->matrix;
        const int64_t keys = keys_width(m), values = values_width(m);
        if (!is_of(&y->q, keys, width) || !is_of(&y->k, keys, width) || !is_of(&y->v, values, width) || !is_of(&y->o, width, values)
            || !is_of(&x->z, values, width) || !is_of(&x->write, m->value_heads, width) || !is_of(&x->fade, m->value_heads, width)) return 0;
    } else {
        const int64_t across = heads_width(y), kept = kept_width(y);
        if (y->kv_heads < 1 || y->heads % y->kv_heads || !is_of(&y->q, across, width) || !is_of(&y->k, kept, width) || !is_of(&y->o, width, across)
            || (!y->v_from_k && !is_of(&y->v, kept, width)) || (lets(y) && !is_of(&y->let, across, width))) return 0;
        if (m->budget && y->kind == GATED && (!is_of(&y->choose_q, m->small_queries * m->small_wide, width) || !is_of(&y->choose_k, m->small_wide, width))) return 0;
    }
    if (y->mixture) {
        const mixture_t *x = y->mixture;
        if (!is_of(&x->route, x->count, width) || (x->shared && (!is_of(&x->share, 1, width) || !step_fits(x->shared, x->shared + 1, x->shared + 2, width)))) return 0;
    } else if (!step_fits(&y->gate, &y->up, &y->down, width)) return 0;
    for (int64_t place = 2 * l; m->streams > 1 && place < 2 * l + 2; place++) {
        const mixing_t *x = &m->mixing[place];
        if (!is_of(&x->down, x->down.outs, all) || !is_of(&x->up, all, x->down.outs) || !is_of(&x->back, m->streams, all)) return 0;
    }
    return !m->table || m->table->layer != l || (is_of(&m->table->key, all, m->table->wide) && is_of(&m->table->value, width, m->table->wide));
}
/* The same with every expert, for whoever brings a layer into memory: 1, or 0 where something is of another size. */
int64_t layer_goes_together(const model_t *m, int64_t l) {
    const layer_t *y = &m->layer[l];
    const product_t *experts = y->mixture ? y->mixture->experts : y->beside ? y->beside->experts : 0;
    const int64_t count = y->mixture ? y->mixture->count : y->beside ? y->beside->count : 0;
    for (int64_t e = 0; e < count; e++) if (!step_fits(&experts[3 * e], &experts[3 * e + 1], &experts[3 * e + 2], m->width)) return 0;
    return layer_fits(m, l);
}

static int64_t pass_through(const model_t *m, state_t *s, state_t **each, int64_t first, int64_t last, const int64_t *tokens, const int32_t *hidden,
                            int64_t count, int64_t from, int32_t *scores, int64_t *best, int64_t *seen, int32_t *out, const int16_t *rows, int32_t *left) {
    const int64_t width = m->width, all = stream_width(m), at0 = each ? 0 : s->read;
    const double began = m->spent ? now() : 0;
    if (count < 1 || from < 0 || from > count || (!each && (at0 + count > s->room || at0 + count > m->positions))) return -1;
    if (first < 0 || first > last || last > m->layers || !tokens == !hidden || (tokens && first) || (!out && last != m->layers)) return -1;
    if (left && out) return -1;  /* (the stream in place of the scores, or beside them) */
    if (tokens) { for (int64_t j = 0; j < count; j++) if (tokens[j] < 0 || tokens[j] >= m->vocab) return -1; }
    else for (int64_t i = 0; i < count * all; i++) if (hidden[i] > m->most || hidden[i] < -m->most) return -1;
    const int reads_table = m->table && first <= m->table->layer && m->table->layer < last;  /* the part has the layer a table is read before */
    if (!reads_table != !rows) return -1;
    if (reads_table) for (int64_t j = 0; j < (each ? count : 1); j++) if (!(each ? each[j] : s)->table_tail) return -1;
    int64_t keeping = 0;  /* layers of the part that keep a matrix */
    for (int64_t l = first; l < last; l++) keeping += !looks_back(&m->layer[l]);
    if (keeping) for (int64_t j = 0; j < (each ? count : 1); j++) if (!(each ? each[j] : s)->matrix) return -1;
    int choosing = 0;  /* the part has a layer that chooses the positions it looks at */
    for (int64_t l = first; l < last; l++) choosing |= chooses(m, &m->layer[l]);
    if (choosing) for (int64_t j = 0; j < (each ? count : 1); j++) if (!(each ? each[j] : s)->chose || !(each ? each[j] : s)->filling) return -1;
    const int64_t values = m->value_heads ? values_width(m) : 0;  /* (a model without such layers says nothing of them) */
    for (int64_t l = first; l < last; l++) if (!layer_fits(m, l)) return -1;
    if (!out && from < count) {
        const mixing_t *x = m->streams > 1 ? &m->mixing[2 * m->layers] : 0;  /* (what several streams are mixed by before the scores: nothing goes back there) */
        if (!is_of(&m->scores, m->vocab, width) || (x && (!is_of(&x->down, x->down.outs, all) || !is_of(&x->up, all, x->down.outs)))) return -1;
    }
    int64_t across = values, kv_width = 1;  /* the most a position's mixing gives in any layer, and the most numbers one keeps of a position's keys */
    for (int64_t l = 0; l < m->layers; l++) {
        const layer_t *y = &m->layer[l];
        if (!looks_back(y)) continue;
        if (heads_width(y) > across) across = heads_width(y);
        if (kept_width(y) > kv_width) kv_width = kept_width(y);
    }
    int64_t widest = all > across ? all : across;  /* (several streams side by side go into a product, and come out of one) */
    if (values && keys_width(m) > widest) widest = keys_width(m);
    if (m->table && m->table->wide > widest) widest = m->table->wide;
    int64_t most_chosen = 0;  /* of a mixture's layers: the most experts a position goes through */
    int beside = 0;           /* some layer's feed-forward step is a dense step beside a mixture */
    int64_t noted = 0, note_first = 0;
    for (int64_t l = 0; l < m->layers; l++) {
        const layer_t *y = &m->layer[l];
        if (seen) { if (l < first) note_first += noted_of(m, y); noted += noted_of(m, y); }
        if (inner_of(y) > widest) widest = inner_of(y);
        if (y->choose_q.outs > widest) widest = y->choose_q.outs;
        if (y->mixture && y->mixture->count > widest) widest = y->mixture->count;  /* a position's scores for the experts lie where sums do */
        if (y->mixture && through(y->mixture) > most_chosen) most_chosen = through(y->mixture);
        if (y->beside && y->beside->count > widest) widest = y->beside->count;
        if (y->beside && y->beside->chosen > most_chosen) most_chosen = y->beside->chosen;
        beside |= y->beside != 0;
    }
    /* What each job remembers lets it go on from where it stands; and where the pass is more than a layer that
       keeps its last positions only writes before it looks, room for that layer's keys and values to lie apart. */
    for (int64_t j = 0; j < (each ? count : 1); j++)
        if (!goes_on(m, each ? each[j] : s, first, last, each ? each[j]->read : at0, each ? 1 : count)) return -1;
    size_t lent_size = 0;
    if (!each)
        for (int64_t l = first, slot = 0; l < last; l++) {
            const layer_t *y = &m->layer[l];
            if (!looks_back(y)) continue;
            const size_t apart = lies_apart(y->window, s->rows[slot++], at0, count) ? (size_t)(2 * ((at0 < y->window - 1 ? at0 : y->window - 1) + count) * kept_width(y)) : 0;
            if (apart > lent_size) lent_size = apart;
        }
    int16_t *lent = lent_size ? grab(sizeof(int16_t) * lent_size) : 0;
    if (lent_size && !lent) return -1;
    atomic_long next = 0;
    room_t room = {{0, 0}, {0, 0}};
    pass_t c = {.m = m, .s = s, .n = count, .at0 = at0, .from = from, .l0 = first, .widest = widest, .kept = kv_width, .seen = seen, .room = &room, .next = &next, .some = 1,
                .noted = noted, .note_at = note_first, .lent = lent, .lent_size = lent_size};
    /* A pass of one position has its products on the threads for one position (as many as the machine's memory
       serves: more only wait for it). Its steps go to the same ones, which are awake for it: the threads kept for
       many positions may be many more, and waking them for a step of one position costs more than the step. */
    c.threads = count == 1 ? m->threads_one : m->threads;
    int64_t looked = count * (at0 + count);  /* positions looked back over, all told: what attention costs goes by it */
    int64_t *where = 0;
    if (each) {
        where = malloc(sizeof(int64_t) * count);
        looked = 0;
        for (int64_t j = 0; j < count; j++) { where[j] = each[j]->read; looked += where[j] + 1; }
        c.each = each; c.where = where;
    }
    c.h = grab(sizeof(int32_t) * count * all);
    if (m->streams > 1) { c.normed = grab(sizeof(int16_t) * count * all); c.back = grab(sizeof(int32_t) * count * m->streams); }
    if (reads_table) {
        c.rows = rows; c.added = grab(sizeof(int16_t) * count * all); c.again = grab(sizeof(int16_t) * count * all);
        for (int64_t j = 0; j < (each ? count : 1); j++)  /* a job that has read nothing has nothing before its first position */
            if (!(each ? each[j] : s)->read) memset((each ? each[j] : s)->table_tail, 0, sizeof(int16_t) * table_reach(m->table) * all);
    }
    if (choosing) {
        c.small_q = grab(sizeof(int16_t) * count * m->small_queries * m->small_wide);
        c.looks = grab(sizeof(int32_t) * count * (m->budget + m->group)); c.looking = grab(sizeof(int64_t) * count);
    }
    c.x = grab(sizeof(int16_t) * count * width); c.q = grab(sizeof(int16_t) * count * across);
    c.mixed = grab(sizeof(int16_t) * count * across); c.inner = grab(sizeof(int16_t) * count * widest); c.halved = grab(sizeof(int32_t) * count);
    c.let = grab(sizeof(int16_t) * count * across);
    if (keeping) {
        c.entering = grab(sizeof(int16_t) * count * entering_width(m));
        c.unit_q = grab(sizeof(int16_t) * count * keys_width(m)); c.unit_k = grab(sizeof(int16_t) * count * keys_width(m));
        c.value = grab(sizeof(int32_t) * count * values); c.written = grab(sizeof(int32_t) * count * m->value_heads);
        c.keeps = grab(sizeof(int64_t) * count * m->value_heads);
        for (int64_t j = 0; j < (each ? count : 1); j++) if (!(each ? each[j] : s)->read) matrices_start(m, each ? each[j] : s, keeping);
    }
    c.high = grab((2 * count + 1) * widest); c.low = c.high + count * widest;  /* one more: a last position without a partner still has a pair's room */
    c.steps = grab(sizeof(int32_t) * count * ((widest + m->run - 1) / m->run));
    c.big = grab(sizeof(int64_t) * count * widest); c.more = grab(sizeof(int64_t) * count * widest);
    c.third = grab(sizeof(int64_t) * count * kv_width);
    c.made = most_chosen ? grab(sizeof(int64_t) * count * most_chosen * width) : 0;
    if (beside) { c.asked = grab(sizeof(int32_t) * count * width); c.read = grab(sizeof(int16_t) * count * width); c.dense = grab(sizeof(int64_t) * count * width); }
    if (each) { for (int64_t j = 0; j < count; j++) if (each[j]->back) each[j]->back->wanted = each[j]->back->count = 0; }  /* (such a pass keeps nothing to go back by) */
    else if (s->back) {
        back_t *b = s->back;
        const int64_t asked = b->wanted < count ? b->wanted : count;  /* (of its last so many positions) */
        c.save = asked > 0 && asked <= b->rows ? b : 0;
        c.save_from = count - asked; c.save_looking = last - first - keeping;
        b->wanted = b->count = 0;  /* what was kept was of the pass before */
        if (c.save) { b->keeping = keeping; b->looking = c.save_looking; b->table_rows = reads_table ? table_reach(m->table) : 0; }
        /* (what the last positions left, as it stands before the pass: brought to the first kept position once
           the positions before that have been summed; a matrix and a group's sum are kept as the pass comes to it) */
        if (c.save && keeping) memcpy(b->tail, s->tail, sizeof(int16_t) * keeping * (m->taps - 1) * entering_width(m));
        if (c.save && reads_table) memcpy(b->table_tail, s->table_tail, sizeof(int16_t) * table_reach(m->table) * all);
    }
    const int64_t expert_rooms = most_chosen ? (c.threads > 1 ? c.threads : 1) : 0;  /* one to a thread that may take an expert */
    c.expert_room = expert_rooms ? calloc((size_t)expert_rooms, sizeof(expert_room_t)) : 0;

    if (tokens && m->embed_runs)
        for (int64_t j = 0; j < count; j++) {
            runs_row(m->embed_runs, tokens[j], width, c.h + j * all);
            for (int64_t i = 0; i < width; i++) c.h[j * all + i] = (int32_t)clamp(shift(c.h[j * all + i], m->embed_in[tokens[j]]), m->most);
        }
    else if (tokens)
        for (int64_t j = 0; j < count; j++)
            for (int64_t i = 0; i < width; i++)
                c.h[j * all + i] = (int32_t)clamp(shift(m->embed[tokens[j] * width + i], m->embed_in[tokens[j]]), m->most);
    else memcpy(c.h, hidden, sizeof(int32_t) * count * all);
    if (tokens)  /* every stream of a position starts as the token's row */
        for (int64_t j = 0; j < count; j++)
            for (int64_t s = 1; s < m->streams; s++) memcpy(c.h + j * all + s * width, c.h + j * all, sizeof(int32_t) * width);
    int64_t slots[2] = {0, 0};  /* layers of the part gone through: those that keep a matrix, those that look back */
    for (int64_t l = first; l < last; l++) {
        const layer_t *y = &m->layer[l];
        c.y = y; c.l = l; c.slot = slots[looks_back(y)]++;
        given_t g;
        if (l > first) c.note_at += noted_of(m, &m->layer[l - 1]);
        if (reads_table && l == m->table->layer) {
            table_step(&c, count);
            if (c.save) {
                tail_after(c.save->table_tail, c.again, all, c.save_from, table_reach(m->table), all);
                memcpy(c.save->again, c.again + c.save_from * all, sizeof(int16_t) * (count - c.save_from) * all);
            }
        }
        if (looks_back(y)) kept_ready(&c, count);
        mixes[y->kind](&c, count, looked);
        if (looks_back(y)) kept_settled(&c, count);
        if (c.save && looks_back(y)) c.save->chooses[c.slot] = chooses(m, y);
        if (c.save && !looks_back(y)) {  /* what each kept position brought to this layer's matrices, and to what its last positions leave */
            const int64_t keys = keys_width(m), ins = entering_width(m), heads = m->value_heads, before = m->taps - 1;
            back_t *b = c.save;
            tail_after(b->tail + c.slot * before * ins, c.entering, ins, c.save_from, before, ins);
            for (int64_t j = c.save_from; j < count; j++) {
                const int64_t at = (j - c.save_from) * keeping + c.slot;
                memcpy(b->unit_q + at * keys, c.unit_q + j * keys, sizeof(int16_t) * keys); memcpy(b->unit_k + at * keys, c.unit_k + j * keys, sizeof(int16_t) * keys);
                memcpy(b->value + at * values, c.value + j * values, sizeof(int32_t) * values);
                memcpy(b->written + at * heads, c.written + j * heads, sizeof(int32_t) * heads); memcpy(b->keeps + at * heads, c.keeps + j * heads, sizeof(int64_t) * heads);
                memcpy(b->entering + at * ins, c.entering + j * ins, sizeof(int16_t) * ins);
            }
        }
        if (y->beside) {
            c.needs = needs_of(m, &y->gate, &y->up, count);
            second_half_reads(&c, count);
            beside_step(&c, count);
            continue;
        }
        if (y->mixture) {
            const mixture_t *x = y->mixture;  /* the router, and a shared expert's score and its first products, take the same values */
            c.needs = needs_of(m, &x->route, 0, count) | (x->shared ? needs_of(m, &x->share, 0, count) | needs_of(m, &x->shared[0], &x->shared[1], count) : 0);
            second_half_reads(&c, count);
            mixture_step(&c, count);
            continue;
        }
        c.needs = needs_of(m, &y->gate, &y->up, count);
        second_half_reads(&c, count);
        g = given(&c, c.big, widest, c.more, widest);
        TIMED(2, product2(m, &y->gate, &y->up, &g));
        c.needs = needs_of(m, &y->down, 0, count);
        each_position(&c, count, curve_all);
        g = given(&c, c.big, widest, 0, 0);
        TIMED(3, product2(m, &y->down, 0, &g));
        each_position(&c, count, m->streams > 1 ? streams_after_mlp : after_mlp);
    }
    if (each) for (int64_t j = 0; j < count; j++) { each[j]->read += 1; if (each[j]->back) each[j]->back->stands = each[j]->read; }
    else {
        s->read = at0 + count;
        if (s->back) s->back->stands = s->read;
        if (c.save) { c.save->from = at0 + c.save_from; c.save->count = count - c.save_from; }
    }

    if (out) memcpy(out, c.h, sizeof(int32_t) * count * all);
    if (left) memcpy(left, c.h, sizeof(int32_t) * count * all);
    const int64_t wanted = out ? 0 : count - from;
    if (wanted) {
        int64_t *all = grab(sizeof(int64_t) * wanted * m->vocab);
        c.n = wanted;
        c.needs = needs_of(m, &m->scores, 0, wanted);
        if (m->streams > 1) streams_read(&c, wanted, 2 * m->layers, from, -1);
        else each_position(&c, wanted, before_scores);
        const given_t g = given(&c, all, m->vocab, 0, 0);
        TIMED(4, product2(m, &m->scores, 0, &g));
        c.sums = all; c.scores = scores; c.best = best;
        each_position(&c, wanted, best_scoring);
        drop(all);
    }
    if (m->spent) m->spent[6] += now() - began;  /* the whole call: what the others leave is norms, turning, the curve, and the rest */
    drop(c.steps); drop(c.h); drop(c.x); drop(c.q); drop(c.mixed); drop(c.let); drop(c.inner); drop(c.halved); drop(c.high); drop(c.big); drop(c.more); drop(c.third); room_free(&room);
    drop(c.made); drop(c.asked); drop(c.read); drop(c.dense); drop(c.normed); drop(c.back); drop(c.added); drop(c.again); drop(c.small_q); drop(c.looks); drop(c.looking);
    drop(c.entering); drop(c.unit_q); drop(c.unit_k); drop(c.value); drop(c.written); drop(c.keeps); drop(c.lent);
    for (int64_t i = 0; i < expert_rooms; i++) expert_room_free(&c.expert_room[i]);
    free(c.expert_room);
    free(where);
    return 0;
}

/* One token through every layer. ``scores`` gets vocab numbers; the best-scoring token is returned. */
int64_t step(const model_t *m, state_t *s, int64_t token, int32_t *scores, int64_t *seen) {
    int64_t best = -1;
    return read_tokens(m, s, &token, 1, 0, scores, &best, seen) ? -1 : best;
}

/* Forget everything past the first ``keep`` positions. Gives 0; or -1, having forgotten nothing, where the job
   has read through layers that keep a matrix and some but not all positions are to go: a matrix is not kept as
   it stood at each of them. (Forgetting them all is starting again: the next pass begins with matrices of nothing.)
   Likewise a job of a part that adds what a table gives, or whose attention chooses the positions it looks at:
   what the last positions left for the next (the sums, a group's keys added up) is kept as it stands only. */
int64_t rewind_to(state_t *s, int64_t keep) {
    if (keep >= s->read) return 0;
    if (keep > 0 && (s->matrix || s->table_tail || s->chose)) return -1;
    s->read = keep < 0 ? 0 : keep;
    return 0;
}

/* A job's matrices put where they stood with ``n`` of the kept positions after them: a head of a layer as it was
   kept and then through those positions, which touches no other head's. So the heads are a pile that threads
   take from, as in the pass that read the positions. */
typedef struct { const model_t *m; state_t *s; int64_t n; _Atomic int64_t next; } stands_t;
static void matrices_stand(void *given, int64_t part, int64_t parts) {
    stands_t *c = given;
    const model_t *m = c->m;
    state_t *s = c->s;
    const back_t *b = s->back;
    const int64_t heads = m->value_heads, key_wide = m->key_wide, wide = m->wide, keys = keys_width(m), values = values_width(m);
    const int64_t keeping = b->keeping, to_a_key = heads / m->key_heads, units = keeping * heads, each = key_wide * wide;
    int64_t read[wide];  /* (what a position reads of its matrix was read when the pass went through: not wanted again, nor how fine) */
    (void)part; (void)parts;
    for (int64_t unit; (unit = atomic_fetch_add(&c->next, 1)) < units; ) {
        const int64_t slot = unit / heads, hd = unit % heads, of_key = (hd / to_a_key) * key_wide;
        int32_t *kept = s->matrix + unit * each;
        int64_t share = b->share[unit], coarser = b->coarser[unit];  /* (its own, so that no two threads write side by side) */
        memcpy(kept, b->matrix + unit * each, sizeof(int32_t) * each);
        for (int64_t j = 0; j < c->n; j++) {
            const int64_t at = j * keeping + slot;
            matrix_position(kept, &share, &coarser, b->unit_k + at * keys + of_key, b->unit_q + at * keys + of_key, b->value + at * values + hd * wide,
                            b->written[at * heads + hd], b->keeps[at * heads + hd], 0, key_wide, wide, read);
        }
        s->share[unit] = share; s->coarser[unit] = coarser;
    }
}

/* A job that says where its matrices and the like stand (``back``) put where it stood when it had read ``keep``
   positions. Gives 0; or -1, the job as it was, where that cannot be done: they stand elsewhere, and ``keep`` is
   not within what the last pass kept to go back by (``back_t``: its last positions can be given back, and taken
   again, until the job reads on). None of them is nothing to bring back: the next pass begins from nothing, and
   until it does they stand where they stood, for the job to be put there again. Of the model only its sizes are
   read, and its threads used (as a pass uses them: they are to be up still): its layers need not be in memory. */
int64_t stand_at(const model_t *m, state_t *s, int64_t keep) {
    back_t *b = s->back;
    if (!b || keep < 0 || keep > s->room) return -1;
    if (!keep || keep == b->stands) { s->read = keep; return 0; }
    if (!b->count || keep < b->from || keep > b->from + b->count) return -1;
    const int64_t n = keep - b->from, keeping = b->keeping, looking = b->looking;  /* (n: the kept positions that stay) */
    if (keeping) {
        /* (Nothing from here on can fail: the job is being changed.) A head's matrix is gone over once to be put back and
           about three times for each position after it, each time about a weight summed: what is worth handing out. */
        const int64_t units = keeping * m->value_heads, ins = entering_width(m), before = m->taps - 1;
        const int64_t parts = m->threads < units ? m->threads : units;
        stands_t c = {m, s, n};
        atomic_init(&c.next, 0);
        if (units * m->key_wide * m->wide * (1 + 3 * n) < m->least || parts < 2) matrices_stand(&c, 0, 1);
        else hand_out(m, parts, matrices_stand, &c);
        memcpy(s->tail, b->tail, sizeof(int16_t) * keeping * before * ins);
        for (int64_t slot = 0; slot < keeping; slot++) tail_after(s->tail + slot * before * ins, b->entering + slot * ins, keeping * ins, n, before, ins);
    }
    if (b->table_rows) {
        const int64_t all = stream_width(m);
        memcpy(s->table_tail, b->table_tail, sizeof(int16_t) * b->table_rows * all);
        tail_after(s->table_tail, b->again, all, n, b->table_rows, all);
    }
    if (s->filling)
        for (int64_t slot = 0; slot < looking; slot++) {
            const int64_t wide = m->small_wide, group = m->group;
            int64_t *sum = s->filling + slot * wide;
            if (!b->chooses[slot]) continue;
            memcpy(sum, b->filling + slot * wide, sizeof(int64_t) * wide);
            for (int64_t j = 0; j < n; j++) {
                if ((b->from + j) % group == 0) memset(sum, 0, sizeof(int64_t) * wide);
                for (int64_t i = 0; i < wide; i++) sum[i] += b->small[(j * looking + slot) * wide + i];
            }
        }
    s->read = b->stands = keep;
    return 0;
}

/* -- a layer a model carries for guessing at tokens to come ------------------------------------------------
   Such a layer is a model of one layer, read as any part that is handed the stream (``read_part``). What it is
   handed is made here: of the token each position reads, and of the streams the position before it left (the
   model's own; or, for a guess further on, this layer's). The reference's ``guessing_layer_spec.Whole.entering``. */
typedef struct {
    product_t token, stream;                  /* a token's row is summed by one matrix, each stream by another */
    const int32_t *gain_token, *gain_stream;  /* the gains of each brought to length one: a width of them, and the streams' widths together */
    int32_t bare[2], by[2];                   /* of the token's row, of the streams: the shift that puts it over its root on its grid, and the one after the gains */
    int64_t floor[3][2];                      /* what stands under the root, and its root: of a token's row, of the model's streams, of this layer's own */
    const int32_t *embed_in;                  /* each token's shift onto the grid the model's streams begin on */
} entering_t;

/* What enters the layer at ``count`` positions that read ``tokens`` and ``streams`` (count x the streams' widths
   together: what the position before each left, all zeros where there is none; with ``own`` this layer's streams,
   else the model's), into ``out`` (as much): the token's row and all the streams as one row are each brought to
   length one, with gains; the token's row is summed by one matrix and every stream by the other; a stream enters
   as its own sum and the token's, cut off at the stream's limit. ``m``: the layer's own record, with the model's
   token table held. Gives 0; or -1, where a token is not one or a stream is past its limit. */
int64_t enter(const model_t *m, const entering_t *e, const int64_t *tokens, const int32_t *streams, int own, int64_t count, int32_t *out) {
    const int64_t width = m->width, all = stream_width(m), each = all / width, rows = count * each;
    if (count < 1 || (!m->embed && !m->embed_runs) || !e->embed_in) return -1;
    if (e->token.cols != width || e->token.outs != width || e->stream.cols != width || e->stream.outs != width) return -1;
    for (int64_t j = 0; j < count; j++) if (tokens[j] < 0 || tokens[j] >= m->vocab) return -1;
    for (int64_t i = 0; i < count * all; i++) if (streams[i] > STREAM || streams[i] < -STREAM) return -1;
    room_t room = {{0, 0}, {0, 0}};
    pass_t c = {.m = m, .widest = width, .room = &room};
    int32_t *row = grab(sizeof(int32_t) * width);
    int16_t *unit = grab(sizeof(int16_t) * rows * width);  /* what goes into a product: the tokens' rows, then the streams */
    int64_t *of_token = grab(sizeof(int64_t) * count * width), *of_stream = grab(sizeof(int64_t) * rows * width);
    c.high = grab((2 * rows + 1) * width); c.low = c.high + rows * width;
    c.steps = grab(sizeof(int32_t) * rows * ((width + m->run - 1) / m->run));
    given_t g;

    c.n = count; c.needs = needs_of(m, &e->token, 0, count);
    for (int64_t j = 0; j < count; j++) {
        const int32_t in = e->embed_in[tokens[j]];
        if (m->embed_runs) runs_row(m->embed_runs, tokens[j], width, row);
        else for (int64_t i = 0; i < width; i++) row[i] = m->embed[tokens[j] * width + i];
        for (int64_t i = 0; i < width; i++) row[i] = (int32_t)clamp(shift(row[i], in), STREAM);
        norm(row, width, e->gain_token, e->bare[0], e->by[0], unit + j * width, e->floor[0]);
        narrowed(&c, unit, j, width);
    }
    g = given(&c, of_token, width, 0, 0);
    product2(m, &e->token, 0, &g);

    c.n = rows; c.needs = needs_of(m, &e->stream, 0, rows);
    for (int64_t j = 0; j < count; j++) {
        norm(streams + j * all, all, e->gain_stream, e->bare[1], e->by[1], unit + j * all, e->floor[own ? 2 : 1]);
        for (int64_t s = 0; s < each; s++) narrowed(&c, unit, j * each + s, width);
    }
    g = given(&c, of_stream, width, 0, 0);
    product2(m, &e->stream, 0, &g);

    for (int64_t j = 0; j < count; j++)
        for (int64_t s = 0; s < each; s++)
            for (int64_t i = 0; i < width; i++)
                out[(j * each + s) * width + i] = (int32_t)clamp(of_token[j * width + i] + of_stream[(j * each + s) * width + i], STREAM);
    drop(row); drop(unit); drop(of_token); drop(of_stream); drop(c.high); drop(c.steps); room_free(&room);
    return 0;
}

/* -- a model laid out beforehand, opened as a file ---------------------------------------------------------
   Laying a model's numbers out for this code is done by the loader (forward.py), which a device without Python
   does not have. So the loader can write what it laid out as one file (image.py): the records above as they
   are, every address in them replaced by where in the file the numbers lie, then the numbers. Here the file is
   mapped into memory and the addresses are put back; nothing is read until it is used, and what is not being
   used can be given back to the system.

   The records are written as this build has them, so a file is for builds that have them alike (it carries
   their sizes, and one that differs is refused). */
#include <stdio.h>
/* A file mapped into memory to be read, read from as a file, and given back: each system's own calls for it. */
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
typedef HANDLE file_t;
static void *file_mapped(const char *path, size_t *size, file_t *file) {
    wchar_t wide[1024];  /* the path comes as UTF-8, whatever this system's own code page is */
    if (!MultiByteToWideChar(CP_UTF8, 0, path, -1, wide, 1024)) return 0;
    *file = CreateFileW(wide, GENERIC_READ, FILE_SHARE_READ, 0, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, 0);
    if (*file == INVALID_HANDLE_VALUE) return 0;
    LARGE_INTEGER length;
    void *base = 0;
    if (GetFileSizeEx(*file, &length) && length.QuadPart > 0) {
        HANDLE mapping = CreateFileMappingW(*file, 0, PAGE_READONLY, 0, 0, 0);
        if (mapping) { base = MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, 0); CloseHandle(mapping); }  /* the view keeps the mapping */
        *size = (size_t)length.QuadPart;
    }
    if (!base) CloseHandle(*file);
    return base;
}
static void file_unmapped(void *base, size_t size, file_t file) { (void)size; UnmapViewOfFile(base); CloseHandle(file); }
static int file_read(file_t file, uint64_t at, void *to, size_t count) {
    OVERLAPPED where = {0};
    DWORD got = 0;
    where.Offset = (DWORD)at; where.OffsetHigh = (DWORD)(at >> 32);
    return ReadFile(file, to, (DWORD)count, &got, &where) && got == count;
}
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
typedef int file_t;
static void *file_mapped(const char *path, size_t *size, file_t *file) {
    *file = open(path, O_RDONLY);
    struct stat seen;
    if (*file < 0 || fstat(*file, &seen) || seen.st_size <= 0) { if (*file >= 0) close(*file); return 0; }
    void *base = mmap(0, (size_t)seen.st_size, PROT_READ, MAP_PRIVATE, *file, 0);
    *size = (size_t)seen.st_size;
    if (base == MAP_FAILED) { close(*file); return 0; }
    return base;
}
static void file_unmapped(void *base, size_t size, file_t file) { munmap(base, size); close(file); }
static int file_read(file_t file, uint64_t at, void *to, size_t count) { return pread(file, to, count, (off_t)at) == (ssize_t)count; }
#endif

/* -- memory a pass works in -----------------------------------------------------------------------------
   A pass of many positions works in hundreds of megabytes, asked for when it starts and handed back when it
   ends. Handed back to the system's allocator, they stay with the process for as long as that allocator
   likes: on macOS up to about a gigabyte of them, for good, so that a device which lets its model go while
   idle went on holding what its largest pass had worked in. And an allocator told to keep nothing made every
   pass pay for fresh memory (a pass sixteen jobs share took 7% longer).

   So the large pieces are taken from the system itself and kept here between passes, which is what the
   allocator's keeping gave, and ``scratch_release`` gives every one not in use back to the system at once:
   whoever lets a model go calls it. Small ones go to the allocator as before. */
#define KEEPS 48                           /* pieces kept between passes at most */
#define FROM_THE_SYSTEM ((size_t)256 << 10)  /* a piece of this size or more is the system's, not the allocator's */
typedef struct { uint64_t bytes, system; char pad[48]; } piece_head_t;  /* before what is handed out: 64 bytes, so that it stays aligned */
static struct { void *at; size_t bytes; uint64_t used; } kept[KEEPS];  /* used: when it was handed back, by a count of such */
static uint64_t kept_clock, taken_of_the_system;
static atomic_flag kept_taken = ATOMIC_FLAG_INIT;
static void kept_lock(void) { while (atomic_flag_test_and_set(&kept_taken)) relax(); }
static void kept_unlock(void) { atomic_flag_clear(&kept_taken); }
#ifdef _WIN32
static void *from_system(size_t bytes) { return VirtualAlloc(0, bytes, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE); }
static void to_system(void *at, size_t bytes) { (void)bytes; VirtualFree(at, 0, MEM_RELEASE); }
#else
static void *from_system(size_t bytes) {
    void *at = mmap(0, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    return at == MAP_FAILED ? 0 : at;
}
static void to_system(void *at, size_t bytes) { munmap(at, bytes); }
#endif

/* A large piece is of a size that is a power of two, so that passes of different lengths ask for few sizes and
   one kept from a pass serves the next of about its length. (Of what is asked for and not written to, the system
   gives no memory.) */
static void *grab(size_t bytes) {
    size_t all = bytes + sizeof(piece_head_t);
    piece_head_t *head = 0;
    if (all < FROM_THE_SYSTEM) {
        if (!(head = malloc(all))) return 0;
        head->bytes = all; head->system = 0;
        return head + 1;
    }
    size_t size = FROM_THE_SYSTEM;
    while (size < all) size <<= 1;
    kept_lock();
    for (int i = 0; i < KEEPS && !head; i++)
        if (kept[i].at && kept[i].bytes == size) { head = kept[i].at; kept[i].at = 0; }
    if (!head) taken_of_the_system++;
    kept_unlock();
    if (!head) {
        if (!(head = from_system(size))) return 0;
        head->bytes = size; head->system = 1;
    }
    return head + 1;
}

/* Handed back: a large piece is kept for the next pass. Where as many are kept as may be, the one handed back
   longest ago goes to the system for it: sizes no pass asks for any more do not stay in the way of those asked for. */
static void drop(void *at) {
    if (!at) return;
    piece_head_t *head = (piece_head_t *)at - 1;
    if (!head->system) { free(head); return; }
    void *gone = 0;
    size_t gone_bytes = 0;
    kept_lock();
    int room = 0;
    for (int i = 0; i < KEEPS; i++) {
        if (!kept[i].at) { room = i; break; }
        if (kept[i].used < kept[room].used) room = i;
    }
    if (kept[room].at) { gone = kept[room].at; gone_bytes = kept[room].bytes; }
    kept[room].at = head; kept[room].bytes = (size_t)head->bytes; kept[room].used = ++kept_clock;
    kept_unlock();
    if (gone) to_system(gone, gone_bytes);
}

/* Every piece kept between passes, given back to the system: how many bytes that was. */
int64_t scratch_release(void) {
    int64_t gone = 0;
    kept_lock();
    for (int i = 0; i < KEEPS; i++)
        if (kept[i].at) { gone += (int64_t)kept[i].bytes; to_system(kept[i].at, kept[i].bytes); kept[i].at = 0; }
    kept_unlock();
    return gone;
}

/* How many large pieces have been asked of the system so far (one that was kept and taken again is not one). */
int64_t scratch_taken(void) {
    kept_lock();
    const int64_t taken = (int64_t)taken_of_the_system;
    kept_unlock();
    return taken;
}

/* The bytes kept between passes now. */
int64_t scratch_kept(void) {
    int64_t held = 0;
    kept_lock();
    for (int i = 0; i < KEEPS; i++) if (kept[i].at) held += (int64_t)kept[i].bytes;
    kept_unlock();
    return held;
}

/* A piece asked for, written over, and handed back, as a pass does: what is kept afterwards (-1: none was to be
   had). For setting the keeping against what it should do. */
int64_t scratch_alone(int64_t bytes) {
    char *at = grab((size_t)bytes);
    if (!at) return -1;
    memset(at, 1, (size_t)bytes);
    drop(at);
    return scratch_kept();
}


#define IMAGE_MAGIC "wholeimg"
#define IMAGE_VERSION 15
typedef struct {
    char magic[8];
    uint64_t version, model_size, layer_size, product_size, layers, model_at, layers_at, size;
    char way[64];   /* the name of the way products marked for it go in a call of many positions; empty: none */
    char below[64]; /* and of the way they go in a call of fewer (model_t.below); empty: none */
    char holds[32]; /* what the file of whole numbers it was laid out from holds, as that file's engine says it; empty: not said */
} image_head_t;

typedef struct { model_t m; layer_t *layers; void *base; size_t size; file_t file; char holds[32]; int lent; /* its threads are someone else's */ } image_t;

static int image_said(char *why, size_t room, const char *what) { if (why && room) snprintf(why, room, "%s", what); return 0; }

/* An address as the file has it (where the numbers lie, from the file's start; 0: none) made an address here.
   Gives 0 for one that lies outside the file. */
static int image_put_back(const image_t *g, const void **field) {
    const uint64_t at = (uint64_t)(uintptr_t)*field;
    if (at >= g->size) return 0;
    *field = at ? (const char *)g->base + at : 0;
    return 1;
}
static int image_product(const image_t *g, product_t *p, const way_t *way) {
    const int marked = p->many != 0;
    p->many = marked ? way : 0;
    if (marked && !way) return 0;
    return image_put_back(g, (const void **)&p->w) && image_put_back(g, (const void **)&p->by) && image_put_back(g, (const void **)&p->bias) &&
           image_put_back(g, (const void **)&p->pair) && image_put_back(g, (const void **)&p->laid);
}

/* Open a model's file with so many threads for a product over one position and for a step over several. Gives
   what ``image_model`` and ``image_close`` take, or 0 with a few words in ``why`` on what was wrong. */
void *image_open(const char *path, int threads_one, int threads, char *why, size_t why_room) {
    size_t size = 0;
    file_t file;
    void *base = file_mapped(path, &size, &file);
    if (!base) { image_said(why, why_room, "the file could not be opened and mapped into memory"); return 0; }
    const image_head_t *head = base;
    image_t *g = calloc(1, sizeof(image_t));
    g->base = base; g->size = size; g->file = file;
    const char *wrong = 0;
    if (g->size < sizeof(image_head_t) || memcmp(head->magic, IMAGE_MAGIC, 8)) wrong = "not a model laid out for this engine";
    else if (head->version != IMAGE_VERSION) wrong = "laid out by another version of the loader";
    else if (head->model_size != sizeof(model_t) || head->layer_size != sizeof(layer_t) || head->product_size != sizeof(product_t))
        wrong = "laid out for a build whose records are not this one's";
    else if (head->size != g->size) wrong = "the file is not whole";
    else if (head->model_at + sizeof(model_t) > g->size || head->layers_at + head->layers * sizeof(layer_t) > g->size) wrong = "the file's records lie outside it";
    const way_t *way = 0;
    if (!wrong && head->way[0]) {
        for (int64_t i = 0; i < WAYS; i++) if (!strncmp(ways[i].name, head->way, sizeof(head->way))) way = &ways[i];
        if (!way) wrong = "laid out for a way of taking sums that this build does not have";
    }
    const way_t *below = 0;
    if (!wrong && way && head->below[0])
        for (int64_t i = 0; i < WAYS; i++) if (!strncmp(ways[i].name, head->below, sizeof(head->below))) below = &ways[i];
    if (!wrong) {
        memcpy(&g->m, (const char *)base + head->model_at, sizeof(model_t));
        if (g->m.layers != (int64_t)head->layers || g->m.run <= 0) wrong = "the file's records do not agree";
        else if (way && !way->takes(g->m.run)) wrong = "laid out for a way of taking sums that this processor cannot go";
        g->m.below = below && below->takes(g->m.run) ? below : 0;
        /* The file may hold its weights only as its ways take them. Calls of fewer positions than its way starts at
           were to go the way below: without that one here they would fall to the sums of a row at a time, which
           have nothing to read. */
        if (!wrong && head->below[0] && !g->m.below && g->m.from > 1) wrong = "laid out for a way of taking the sums of few positions that this build or processor does not have";
    }
    if (!wrong) {
        g->layers = malloc(sizeof(layer_t) * (size_t)head->layers);
        memcpy(g->layers, (const char *)base + head->layers_at, sizeof(layer_t) * (size_t)head->layers);
        model_t *m = &g->m;
        int whole = image_put_back(g, (const void **)&m->embed) && image_put_back(g, (const void **)&m->embed_in) && image_put_back(g, (const void **)&m->gain_last) && image_put_back(g, (const void **)&m->each_last) && image_put_back(g, (const void **)&m->cap) &&
                    image_put_back(g, (const void **)&m->exp) &&
                    image_put_back(g, (const void **)&m->signs) && image_product(g, &m->scores, way);
        for (uint64_t l = 0; whole && l < head->layers; l++) {
            layer_t *y = &g->layers[l];
            product_t *each[] = {&y->q, &y->k, &y->v, &y->o, &y->gate, &y->up, &y->down};
            for (int i = 0; whole && i < 7; i++) whole = image_product(g, each[i], way);
            whole = whole && image_put_back(g, (const void **)&y->gain_attn) && image_put_back(g, (const void **)&y->gain_mlp) && image_put_back(g, (const void **)&y->curve) &&
                    image_put_back(g, (const void **)&y->cos) && image_put_back(g, (const void **)&y->sin) &&
                    image_put_back(g, (const void **)&y->each_attn) && image_put_back(g, (const void **)&y->each_mlp) && image_put_back(g, (const void **)&y->down_by) &&
                    image_put_back(g, (const void **)&y->gain_q) && image_put_back(g, (const void **)&y->gain_k) &&
                    image_put_back(g, (const void **)&y->gain_back_attn) && image_put_back(g, (const void **)&y->gain_back_mlp) &&
                    image_put_back(g, (const void **)&y->each_back_attn) && image_put_back(g, (const void **)&y->each_back_mlp);
            if (y->mixture) wrong = "a model whose feed-forward step is a mixture of experts is not read from a file laid out yet";
            if (y->kind != ATTENTION && y->kind != NORMED) wrong = "a model whose layers mix their positions by a gate or a matrix is not read from a file laid out yet";
        }
        if (!whole && !wrong) wrong = "the file points outside itself";
        m->layer = g->layers;
        m->threads_one = threads_one < 1 ? 1 : threads_one; m->threads = threads < 1 ? 1 : threads;
        m->pool = pool_new(m->threads > m->threads_one ? m->threads : m->threads_one, 200);
        m->spent = 0; m->done = 0;
        memcpy(g->holds, head->holds, sizeof(g->holds)); g->holds[sizeof(g->holds) - 1] = 0;
    }
    if (wrong) { image_said(why, why_room, wrong); free(g->layers); file_unmapped(base, g->size, g->file); free(g); return 0; }
    return g;
}
const model_t *image_model(const void *image) { return &((const image_t *)image)->m; }
/* Where a product's numbers start in the file: its weights as they come if the file has them (and they are not
   another piece's), else what the loader wrote next, the rows' shifts. */
static const char *image_first(const product_t *p, int others) { return p->w && !others ? (const char *)p->w : (const char *)p->by; }
/* Bytes of the file that a piece of the model lies in: a layer (0 and up), the token table (-1), or what turns
   the stream into scores (-2). Taken from where the pieces lie, one after another as the loader wrote them:
   the table, then the scores and the small tables every layer reads, then each layer. Gives -1 for no such
   piece, or for a file that does not have them in that order. */
static int64_t image_span(const image_t *g, int64_t piece, const char **from) {
    const model_t *m = &g->m;
    const char *base = g->base, *end = base + g->size;
    const int tied = (const void *)m->scores.w == (const void *)m->embed;
    const char *table = (const char *)m->embed, *scores = image_first(&m->scores, tied);
    if (piece < -2 || piece >= m->layers || !m->layers || !table || !scores) return -1;
    const char *first = image_first(&g->layers[0].q, 0);
    if (!(base < table && table < scores && scores < first)) return -1;
    for (int64_t l = 0; l < m->layers; l++) {
        const char *here = image_first(&g->layers[l].q, 0), *next = l + 1 < m->layers ? image_first(&g->layers[l + 1].q, 0) : end;
        if (!(here < next && next <= end)) return -1;
        if (l == piece) { *from = here; return (int64_t)(next - here); }
    }
    *from = piece == -1 ? table : scores;
    return piece == -1 ? (int64_t)(scores - table) : (int64_t)(first - scores);
}
int64_t image_bytes(const void *image, int64_t piece) { const char *from; return image_span(image, piece, &from); }
/* Bring a piece into memory now. Without this a piece is only read from the file when a pass first comes to
   each of its pages, and the first tokens are as slow as that.

   First the piece is read as a file is, in large blocks, into a buffer that is thrown away: that fills the
   system's cache, which the mapping's pages are. Asking for the pages one at a time through the mapping reads
   a disk at a quarter of that (timed on a file not in the cache, 1.66 GiB from an Apple SSD: a byte of every
   page 1.0 GiB/s, the same from 8 threads 2.1, after telling the system the range will be needed 2.4, read as
   a file first 4.2; reference/map_cold.c). Then a byte of every page (the smallest a system has; a page read
   twice is read once), which makes the pages this program's. Where the file was in the cache already, the
   first step costs a copy of the piece through the buffer and reads nothing.

   Gives the piece's bytes, or -1 as ``image_bytes`` does. */
int64_t image_hold(const void *image, int64_t piece) {
    const image_t *g = image;
    const char *from;
    const int64_t bytes = image_span(g, piece, &from);
    const size_t block = (size_t)8 << 20;
    char *scratch = bytes > 0 ? malloc(block) : 0;
    for (int64_t at = 0; scratch && at < bytes; at += (int64_t)block)
        if (!file_read(g->file, (uint64_t)(from - (const char *)g->base) + (uint64_t)at, scratch, bytes - at < (int64_t)block ? (size_t)(bytes - at) : block)) break;
    free(scratch);
    volatile char seen = 0;
    for (int64_t at = 0; at < bytes; at += 4096) seen += from[at];
    (void)seen;
    return bytes;
}
/* Say that a piece's pages are not needed for now, where the system takes such a word (not on Windows): whole
   pages inside the piece only, so nothing of its neighbours goes. A page read again is read from the file. */
void image_let_go(const void *image, int64_t piece) {
#ifndef _WIN32
    const char *from;
    const int64_t bytes = image_span(image, piece, &from);
    const uintptr_t page = (uintptr_t)sysconf(_SC_PAGESIZE);
    if (bytes <= 0) return;
    const uintptr_t first = ((uintptr_t)from + page - 1) / page * page, last = ((uintptr_t)from + (uintptr_t)bytes) / page * page;
    if (last > first) madvise((void *)first, last - first, MADV_DONTNEED);
#else
    (void)image; (void)piece;
#endif
    scratch_release();  /* and what passes worked in: whoever lets a piece go is making room */
}
/* Hand its work out to these threads (a pool made elsewhere, as ``pool_new`` makes one, and freed there) in place
   of the ones it made for itself: several models then share one set of threads, and how many take part is no
   longer fixed by what the file was opened with. */
void image_use_pool(void *image, void *pool) {
    image_t *g = image;
    if (g->m.pool && !g->lent) pool_free(g->m.pool);
    g->m.pool = pool; g->lent = 1;
}
/* Whether the scores are taken against the token table itself (then giving scores needs the table held too). */
int image_tied(const void *image) { const model_t *m = &((const image_t *)image)->m; return (const void *)m->scores.w == (const void *)m->embed; }
/* What the file it was laid out from holds (see image.py): two devices that say the same compute the same model. */
const char *image_holds(const void *image) { return ((const image_t *)image)->holds; }
void image_close(void *image) {
    image_t *g = image;
    if (!g) return;
    if (g->m.pool && !g->lent) pool_free(g->m.pool);
    free(g->layers); file_unmapped(g->base, g->size, g->file); free(g);
    scratch_release();
}

/* What a job remembers, for whoever has no loader to make it: room for ``room`` tokens over ``layers`` layers
   (a part of the model remembers its own layers only). Of a model whose layers all look back and keep as much of
   a position as the first does (which part the layers are is then all the same); of another, nothing (0). */
state_t *state_of(const model_t *m, int64_t layers, int64_t room) {
    if (layers < 0 || layers > m->layers) return 0;
    for (int64_t l = 0; l < m->layers; l++) if (!looks_back(&m->layer[l]) || kept_width(&m->layer[l]) != kept_width(&m->layer[0])) return 0;
    const int64_t each = m->layers ? kept_width(&m->layer[0]) : 0;
    const size_t count = (size_t)(layers * room * each);
    state_t *s = calloc(1, sizeof(state_t));
    int64_t *lies = calloc((size_t)(3 * (layers ? layers : 1)), sizeof(int64_t));  /* where each layer's begin, its rows, the earliest it has */
    if (!s || !lies) { free(s); free(lies); return 0; }
    const int64_t some = layers ? layers : 1;
    for (int64_t l = 0; l < layers; l++) { lies[l] = l * room * each; lies[some + l] = room; }  /* (a row for every position) */
    s->room = room; s->start = lies; s->rows = lies + some; s->oldest = lies + 2 * some;
    s->keys = calloc(count ? count : 1, sizeof(int16_t)); s->values = calloc(count ? count : 1, sizeof(int16_t));
    if (!s->keys || !s->values) { free(s->keys); free(s->values); free(lies); free(s); return 0; }
    return s;
}
state_t *state_new(const model_t *m, int64_t room) { return state_of(m, m->layers, room); }
void state_free(state_t *s) { if (s) { free(s->keys); free(s->values); free((void *)s->start); free(s); } }
int64_t state_read(const state_t *s) { return s->read; }
int64_t state_room(const state_t *s) { return s->room; }
/* Say how many tokens it has read (after their layers' memory was brought from elsewhere). */
void state_stands_at(state_t *s, int64_t read) { s->read = read < 0 ? 0 : (read > s->room ? s->room : read); }
/* What the ``at``-th of its layers remembers: its rows x (kv_heads * head) numbers each; where it has a row for every
   position (as what ``state_of`` makes has), the tokens read first. */
int16_t *state_keys(state_t *s, const model_t *m, int64_t at) { (void)m; return keys_of(s, at); }
int16_t *state_values(state_t *s, const model_t *m, int64_t at) { (void)m; return values_of(s, at); }
int64_t model_vocab(const model_t *m) { return m->vocab; }
int64_t model_positions(const model_t *m) { return m->positions; }
int64_t model_layers(const model_t *m) { return m->layers; }
int64_t model_width(const model_t *m) { return m->width; }
/* (of its first layer: for whoever holds a model whose layers are all of one size, as ``state_of`` makes memory for) */
int64_t model_kv_heads(const model_t *m) { return m->layer[0].kv_heads; }
int64_t model_head(const model_t *m) { return m->layer[0].head; }
/* Whether that is so: every layer has as many heads to remember, of the same width, as the first. */
int model_layers_alike(const model_t *m) {
    for (int64_t l = 1; l < m->layers; l++) if (m->layer[l].kv_heads != m->layer[0].kv_heads || m->layer[l].head != m->layer[0].head) return 0;
    return 1;
}

/* Scores as a model gives them out, where they lie: of one that bends them, each bent by its table (a score
   under 0 as its size is, and under 0; a size past the table to the table's last); of any other, as they are.
   For whoever holds a model without the file of its numbers (a device written in another language). */
int model_bends(const model_t *m) { return m->cap != 0; }
void bent(const model_t *m, int32_t *scores, int64_t count) {
    if (!m->cap) return;
    for (int64_t i = 0; i < count; i++) {
        const int64_t size = scores[i] < 0 ? -(int64_t)scores[i] : scores[i];
        const int32_t to = m->cap[size < m->cap_count ? size : m->cap_count - 1];
        scores[i] = scores[i] < 0 ? -to : to;
    }
}
