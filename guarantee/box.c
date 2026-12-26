/* Step 3, item 3 of the proof: the largest expected value over all reading laws in a box, bounded from
   above by duality. The result is valid for any multipliers; the search only looks for small results.

   value, if_bad, if_good: [reading][corner], the payoff and the two chances at the four corners of the
   box for one reading. Returns the smallest value found of
     a0 + a1 + w0 mean[0] + w1 mean[1]
       + sum over readings of max over corners (value - (a0 + w0 r) if_bad - (a1 + w1 r) if_good). */
#include <math.h>

static double best_corner(const double *adjusted, const double *if_bad, const double *if_good, double a0,
                          double a1, int *which) {
  double best = -INFINITY;
  for (int c = 0; c < 4; c++) {
    double v = adjusted[c] - a0 * if_bad[c] - a1 * if_good[c];
    if (v > best) {
      best = v;
      *which = c;
    }
  }
  return best;
}

static double box_bound(int levels, const double *value, const double *if_bad, const double *if_good,
                        const double *reward, double belief, const double *mean, int count,
                        const double *multiplier, double span) {
  double best = INFINITY, adjusted[4 * levels];
  int which = 0;
  for (int i = 0; i < count; i++)
    for (int j = 0; j < count; j++) {
      double w0 = (1 - belief) * multiplier[i], w1 = belief * multiplier[j];
      double constant = w0 * mean[0] + w1 * mean[1], a0 = 0, a1 = 0;
      for (int y = 0; y < levels; y++)
        for (int c = 0; c < 4; c++) {
          int k = 4 * y + c;
          adjusted[k] = value[k] - reward[y] * (w0 * if_bad[k] + w1 * if_good[k]);
        }
      for (int round = 0; round < 4; round++) {
        /* adjust a0, then a1, until the chosen corners add up to a total chance of one */
        for (int law = 0; law < 2; law++) {
          double low = -span, high = span;
          const double *chance = law ? if_good : if_bad;
          for (int halving = 0; halving < 26; halving++) {
            double middle = (low + high) / 2, x0 = law ? a0 : middle, x1 = law ? middle : a1, total = 0;
            for (int y = 0; y < levels; y++) {
              best_corner(adjusted + 4 * y, if_bad + 4 * y, if_good + 4 * y, x0, x1, &which);
              total += chance[4 * y + which];
            }
            if (total > 1)
              low = middle;
            else
              high = middle;
          }
          if (law)
            a1 = (low + high) / 2;
          else
            a0 = (low + high) / 2;
        }
        double result = a0 + a1 + constant;
        for (int y = 0; y < levels; y++)
          result += best_corner(adjusted + 4 * y, if_bad + 4 * y, if_good + 4 * y, a0, a1, &which);
        if (result < best - 1e-7 * span)
          best = result;
        else {
          if (result < best) best = result;
          break;
        }
      }
    }
  return best;
}

/* The same for every belief on the grid. */
void box_bounds(int grid, int levels, const double *value, const double *if_bad, const double *if_good,
                const double *reward, const double *belief, const double *mean, int count,
                const double *multiplier, double span, double *out) {
  for (int i = 0; i < grid; i++)
    out[i] = box_bound(levels, value + 4 * levels * i, if_bad, if_good, reward, belief[i], mean, count,
                       multiplier, span);
}
