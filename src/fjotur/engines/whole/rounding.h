/* The steps that round, written once for every core.

   Sums of products are exact however a device adds them up, so each device has its own way of taking them.
   What is done to a sum afterwards is not: a half goes one way or the other, a number past its limit is cut
   off here and not there. Those rules are these functions and nothing else. The processor's core includes
   this file as it is; the card's kernels are given the same text (``card_fused``). The reference
   (``reference/integer_spec.py``) says the same in its own words, and every core is set against it.

   Written in what C and a card's compiler both take. Before it is read, ``whole`` is a 64-bit whole number
   and ``ROUNDS`` is whatever a function is declared with there. A right shift of a negative number is taken
   to round down, as it does on every compiler this was built with (the check against the reference would
   show one where it does not). */

/* n / 2^by to the nearest whole number, halves upward. ``by`` may be negative: then nothing is lost (and it is
   a multiplication: shifting a negative number left is not defined). */
ROUNDS whole shift(whole n, whole by) { return by > 0 ? (n + ((whole)1 << (by - 1))) >> by : n * ((whole)1 << (-by)); }

/* n, cut off at ``limit`` either way. */
ROUNDS whole clamp(whole n, whole limit) { return n > limit ? limit : (n < -limit ? -limit : n); }

/* n / 2^by to the nearest whole number (halves upward), cut off at ``most`` either way, whatever ``by`` is: where
   a number's own scale is part of it (a gain's, a row's), it has no bound a model could not pass. More than 62
   leaves nothing (of a number below 2^61); under 0 the number is doubled -by times, and one that would pass
   the limit is the limit. */
ROUNDS whole onto(whole n, whole by, whole most) {
    if (by > 0) return clamp((n + ((whole)1 << ((by > 62 ? 62 : by) - 1))) >> (by > 62 ? 62 : by), most);
    whole up = by < -62 ? 62 : -by;
    whole room = most >> up;
    return n > room ? most : (n < -room ? -most : clamp(n * ((whole)1 << up), most));
}

/* What a product's sum becomes: the bias joined, put on the grid the next step takes, cut off at its limit
   (``no_limit`` where the reference sets none: no sum comes near it). */
ROUNDS whole no_limit(void) { return (whole)1 << 62; }
ROUNDS whole summed(whole total, whole bias, whole by, whole limit) { return clamp(shift(total + bias, by), limit); }

/* -- normalising a row: every number over the root of the sum of the row's squares ---------------------------
   A row is shifted down first so that its numbers fit 14 bits (their squares 28); the sum of the squares is
   brought to 22 bits; its root is taken in floating point and set right by comparing; and dividing by the root
   is multiplying by 2^22 over it, kept to 12 bits. */

/* How far a row whose largest number (either way) is ``largest`` is shifted down: 0, 2, ... 10 bits. */
ROUNDS whole down_to_14_bits(whole largest) {
    whole down = 0;
    for (whole fits = 16384; down < 10 && largest >= fits; fits *= 4) down += 2;
    return down; }

/* A row of small numbers (a head's query or key, before it is brought to length one) is doubled first: how many
   times, so that its largest number (either way) has 14 bits. 0 to 14; a row of nothing is doubled 14 times and
   stays nothing. Without it the squares of such a row add up to so little that the root's reciprocal passes the
   12 bits it is kept to, and the row comes out short. The stream's rows are never doubled. */
ROUNDS whole doubled_to_14_bits(whole largest) {
    whole up = 0;
    for (whole fits = 8192; up < 14 && largest < fits; fits /= 2) up += 1;
    return up; }

/* A row of numbers of up to 32 bits (what a layer that keeps a matrix reads) is shifted down by up to 18 bits:
   0, 2, ... 18. For a row within 24 bits this is ``down_to_14_bits``. */
/* How many times a position's products (a curve's value times an up's) are halved so that the largest of them,
   either way, is within 15 bits: 17 at most, for a largest of 2^31 or more (which no such product is: 15, then). */
ROUNDS whole halved_to_15_bits(whole largest) {
    whole times = 0;
    for (whole fits = 32768; times < 17 && largest >= fits; fits *= 2) times += 1;
    return times;
}
ROUNDS whole down_to_14_bits_of_32(whole largest) {
    whole down = 0;
    for (whole fits = 16384; down < 18 && largest >= fits; fits *= 4) down += 2;
    return down; }

/* How many pairs of bits the sum of the squares (over 2^14) is moved up so that 22 of its bits are used: 0 to 7. */
ROUNDS whole up_to_22_bits(whole total) {
    whole top = total >> 14, up = 0;
    for (whole fits = 1048576; up < 7 && top < fits; fits /= 4) up += 1;
    return up; }

/* 2^22 over the root of that sum, moved up as ``up_to_22_bits`` says: at most 4096. */
ROUNDS whole over_root(whole total, whole up) {
    whole top = total >> 14, rest = total & 16383;
    whole u = (top << (2 * up)) + (rest >> (2 * (7 - up)));
    whole root = (whole)sqrt((double)u);
    if (root * root > u) root -= 1;
    if ((root + 1) * (root + 1) <= u) root += 1;
    if (root < 1) root = 1;
    whole over = 4194304 / root;
    return over > 4096 ? 4096 : over; }

/* -- attention: what each key counts for, out of all of them ------------------------------------------------
   ``e`` over the total, to 16 bits, by a 12-bit reciprocal: the total is brought down to 12 bits first. */

/* How many bits the total is past 12: 0 to 30. */
ROUNDS whole bits_past_12(whole total) {
    whole past = 0;
    for (whole fits = 4096; past < 30 && total >= fits; fits *= 2) past += 1;
    return past; }

/* 2^23 over the total brought down by ``past`` bits. */
ROUNDS whole over_total(whole total, whole past) { return 8388608 / (total >> past); }

/* What a key whose part is ``e`` counts for. */
ROUNDS whole share_of(whole e, whole over, whole past) { return (e * over) >> (past + 7); }

/* -- narrowing a run of values to 8 bits --------------------------------------------------------------------
   The smallest whole number that brings the run's largest value (either way) within 127: what every value of
   the run is divided by, and what the run's sum is multiplied back by. */
ROUNDS whole step_of(whole largest) { return largest > 127 ? (largest + 126) / 127 : 1; }

/* A value that enters a product is a 16-bit number: every step that makes one cuts it off there, and what a
   run's step can be (259 at most), and with it what the sums after it have room for, is reckoned from that. A
   value that is not one (a table that is not a model's can make one) is taken as nothing and counted in
   ``past``: the sums after it then stay within their room, and whoever takes the pass's results refuses them. */
ROUNDS whole entering(whole x, int* past) { if (x > 32767 || x < -32768) { *past += 1; return 0; } return x; }

/* -- a layer that keeps a matrix ----------------------------------------------------------------------------
   Each head keeps a matrix of 32-bit numbers, how much of it counts (its share, of 2^31) and how many times it
   has been halved to make room (it stands that many times coarser). What a position does to the three, and
   what it reads, in the order the reference gives (``a_position_at_a_time``): the numbers below are that
   order's. The sums of a matrix's columns against a key or a query are exact, and each device's own. */

ROUNDS whole all_of_it(void) { return (whole)1 << 31; }          /* a share of all of a matrix; a half of it is the least a share stays at */
ROUNDS whole matrix_limit(void) { return 2147483647; }           /* of a number of a matrix, and of what is written before the share divides it */
ROUNDS whole matrix_room(void) { return (whole)1 << 30; }        /* the most a number of a matrix is when a position begins */
ROUNDS whole coarsest(void) { return 12; }                       /* how many times a matrix can have been halved */

/* A number halved so many times, rounded each time (which is not that many bits dropped at once). */
ROUNDS whole halved(whole n, whole times) {
    for (; times > 0; times -= 1) n = shift(n, 1);
    return n; }

/* 1. A matrix whose largest number (either way) is past the room a position needs is halved once, if it can
      still be; its numbers are then cut off at that room (which only a matrix halved as often as can be meets). */
ROUNDS whole halved_before(whole largest, whole coarser) { return largest > matrix_room() && coarser < coarsest() ? 1 : 0; }

/* 2. The share after what the position keeps of the matrix. */
ROUNDS whole share_after(whole share, whole keeps) { return shift(share * keeps, 31); }
/*    While it is a half or less and the matrix stands coarser than it began, the share is doubled and the matrix
      stands one finer: how many times. (Then, if the share is still a half or less, every number of the matrix
      is multiplied by it, ``faded``, and the share is all of it again.) */
ROUNDS whole made_finer(whole share, whole coarser) {
    whole times = 0;
    while (times < coarser && share * ((whole)1 << times) <= all_of_it() / 2) times += 1;
    return times; }
ROUNDS whole faded(whole n, whole share) { return shift(n * share, 31); }

/* 3. What a matrix gives for a key in one of its columns, from that column's sum against the key: on the grid 7
      bits finer than a value's, times the share. */
ROUNDS whole given_for_key(whole sum, whole coarser, whole share) { return shift(clamp(shift(sum, 17 - coarser), matrix_limit()) * share, 31); }

/* 4. What is written into a column: the value (24 bits) less what the matrix gave, times how much is written (of
      2^16), divided by the share. */
ROUNDS whole written_for(whole value, whole there, whole written, whole share) {
    whole change = clamp(shift((value * 128 - there) * written, 16), matrix_limit());
    return shift(change * (((whole)1 << 62) / share), 31); }
/*    If the largest of what is written (either way), times a key's largest, would pass the room on the matrix's
      grid, the matrix is halved first: how many times (5 at most, and never past the coarsest). */
ROUNDS whole halved_for(whole largest, whole coarser) {
    whole times = 0;
    while (times < 5 && coarser + times < coarsest() && largest >= ((whole)268435456 << (coarser + times))) times += 1;
    return times; }

/* 5. A number of the matrix after it takes the key's number times what is written into its column. */
ROUNDS whole taken(whole kept, whole key, whole stored, whole coarser) { return clamp(kept + shift(key * stored, 13 + coarser), matrix_limit()); }

/*    The same in 32-bit numbers, for a matrix that stands at most 3 coarser (nearly every one does) and what is
      written under 2^28 times 2^coarser either way (``halved_for`` has seen to it). What is written comes in two
      parts: ``high``, it over 2^by rounded down, and ``low``, what that leaves (not negative), ``by`` being 13 +
      coarser. Neither part's product with a key's number passes 32 bits, the two rounded apart add up to the
      product rounded whole, and a number of the matrix within its room plus all of it stays within the limit:
      so nothing is cut off, and this is ``taken`` to the bit. */
ROUNDS int taken_narrow(int kept, int key, int high, int low, int by) { return kept + key * high + ((key * low + (1 << (by - 1))) >> by); }
ROUNDS whole takes_narrow(whole largest, whole coarser) { return coarser <= 3 && largest < ((whole)268435456 << coarser) ? 1 : 0; }

/* 6. What is read of a column, from its sum against the query: summed one bit short of its grid (so that, times
      a share above a half, nothing that fits the grid is cut off before the share multiplies), times the share.
      ``finer_read``: how many bits finer a value's grid is than the grid of what is read (fewer, if negative). */
ROUNDS whole read_of(whole sum, whole coarser, whole finer_read, whole share) {
    return clamp(shift(clamp(shift(sum, 25 + finer_read - coarser), matrix_limit()) * share, 30), matrix_limit()); }
