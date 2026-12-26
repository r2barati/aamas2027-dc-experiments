/* The stock problem solved week by week, backwards.

   The state is the stock x and the belief b that demand is in its high regime. Values are kept on a grid,
   values[x][b], with straight lines between beliefs. In each week the agent first chooses a report (0 none,
   1 cheap, 2 dear), then an order. */
#include <math.h>
#include <string.h>

typedef struct {
  int stocks, beliefs, demands; /* number of stock levels, beliefs and demand levels */
  const double *q;              /* q[b][d]: chance of demand d */
  const double *now;            /* now[y][b]: average income of the week with stock y after the order */
  const int *next_cell;  /* next_cell[b][d], w[b][d]: grid cell and weight of the belief after demand d */
  const int *next_stock; /* next_stock[y][d]: stock after demand d */
  const double *w;
  const double *answer_chance; /* the three answer_* arrays, [report and answer][b]: chance of the answer,
                                  then cell and weight */
  const int *answer_cell;
  const double *answer_weight;
  const double *price; /* price of each report */
} Model;

/* One week. plan: the report to use, or -1 for the best one. Also stores, if asked, the value of every report
   (report_value) and of every stock level after ordering (order_value). */
static void week(const Model *m, const double *V, int plan, double *out, double *report_value,
                 double *order_value) {
  int stocks = m->stocks, beliefs = m->beliefs, demands = m->demands;
  double O[stocks * beliefs], Q[stocks * beliefs];
  for (int y = 0; y < stocks; y++) {
    for (int b = 0; b < beliefs; b++) {
      double s = m->now[y * beliefs + b];
      const double *qb = m->q + b * demands;
      const int *ib = m->next_cell + b * demands;
      const double *wb = m->w + b * demands;
      for (int d = 0; d < demands; d++) {
        const double *v = V + m->next_stock[y * demands + d] * beliefs + ib[d];
        s += qb[d] * (v[0] * (1 - wb[d]) + v[1] * wb[d]);
      }
      Q[y * beliefs + b] = s;
    }
  }
  memcpy(O, Q, sizeof O);
  for (int y = stocks - 2; y >= 0; y--) {
    for (int b = 0; b < beliefs; b++) {
      if (O[(y + 1) * beliefs + b] > O[y * beliefs + b]) {
        O[y * beliefs + b] = O[(y + 1) * beliefs + b];
      }
    }
  }
  if (order_value) {
    memcpy(order_value, Q, sizeof Q);
  }
  for (int x = 0; x < stocks; x++) {
    for (int b = 0; b < beliefs; b++) {
      double best = -INFINITY;
      for (int a = 0; a < 3; a++) {
        if (plan >= 0 && a != plan && !report_value) {
          continue;
        }
        double v = O[x * beliefs + b];
        if (a) {
          v = -m->price[a - 1];
          for (int o = 0; o < 2; o++) {
            int k = ((a - 1) * 2 + o) * beliefs + b;
            const double *z = O + x * beliefs + m->answer_cell[k];
            v += m->answer_chance[k] * (z[0] * (1 - m->answer_weight[k]) + z[1] * m->answer_weight[k]);
          }
        }
        if (report_value) {
          report_value[(a * stocks + x) * beliefs + b] = v;
        }
        if (plan < 0 ? v > best : a == plan) {
          best = v;
        }
      }
      out[x * beliefs + b] = best;
    }
  }
}

/* Value at the start, for a fixed list of reports or, without one, for the best use of them. */
double run(const Model *m, int weeks, const int *plan, int stock0, int cell0, double weight0, double *A,
           double *Q) {
  int S = m->stocks * m->beliefs;
  double V[2][S];
  memset(V, 0, sizeof V);
  int c = 0;
  for (int t = weeks - 1; t >= 0; t--) {
    week(m, V[c], plan ? plan[t] : -1, V[1 - c], A ? A + 3 * S * t : 0, Q ? Q + S * t : 0);
    c = 1 - c;
  }
  return V[c][stock0 * m->beliefs + cell0] * (1 - weight0) + V[c][stock0 * m->beliefs + cell0 + 1] * weight0;
}

/* Improves a fixed list of reports: always the best change of a single week, until none helps. */
double improve(const Model *m, int weeks, int *plan, int stock0, int cell0, double weight0) {
  int S = m->stocks * m->beliefs;
  double after[(weeks + 1) * S], tmp[2][S];
  double cur = -INFINITY;
  for (;;) {
    memset(after + weeks * S, 0, S * sizeof(double));
    for (int t = weeks - 1; t >= 0; t--) {
      week(m, after + (t + 1) * S, plan[t], after + t * S, 0, 0);
    }
    double v0 =
        after[stock0 * m->beliefs + cell0] * (1 - weight0) + after[stock0 * m->beliefs + cell0 + 1] * weight0;
    if (v0 <= cur + 1e-9) {
      return cur;
    }
    cur = v0;
    double best_value = v0;
    int best_week = -1, best_report = 0;
    for (int t = 0; t < weeks; t++) {
      for (int a = 0; a < 3; a++) {
        if (a != plan[t]) {
          int c = 0;
          week(m, after + (t + 1) * S, a, tmp[0], 0, 0);
          for (int k = t - 1; k >= 0; k--) {
            week(m, tmp[c], plan[k], tmp[1 - c], 0, 0);
            c = 1 - c;
          }
          double v = tmp[c][stock0 * m->beliefs + cell0] * (1 - weight0) +
                     tmp[c][stock0 * m->beliefs + cell0 + 1] * weight0;
          if (v > best_value + 1e-9) {
            best_value = v;
            best_week = t;
            best_report = a;
          }
        }
      }
    }
    if (best_week < 0) {
      return cur;
    }
    plan[best_week] = best_report;
  }
}

/* Best use of reports when each costs an extra charge charge[t] in week t. bought[t]: expected number bought
   in week t, from the same steps run forwards. */
double charged(const Model *m0, int weeks, const double *charge, int stock0, int cell0, double weight0,
               double *A, double *Q, double *bought) {
  int stocks = m0->stocks, beliefs = m0->beliefs, demands = m0->demands, S = stocks * beliefs;
  double V[2][S];
  memset(V, 0, sizeof V);
  int c = 0;
  double p0[2] = {m0->price[0], m0->price[1]}, pr[2];
  Model m = *m0;
  m.price = pr;
  for (int t = weeks - 1; t >= 0; t--) {
    pr[0] = p0[0] + charge[t];
    pr[1] = p0[1] + charge[t];
    week(&m, V[c], -1, V[1 - c], A + 3 * S * t, Q + S * t);
    c = 1 - c;
  }
  double val = V[c][stock0 * beliefs + cell0] * (1 - weight0) + V[c][stock0 * beliefs + cell0 + 1] * weight0;
  double mass[2][S];
  memset(mass, 0, sizeof mass);
  c = 0;
  mass[0][stock0 * beliefs + cell0] = 1 - weight0;
  mass[0][stock0 * beliefs + cell0 + 1] = weight0;
  for (int t = 0; t < weeks; t++) {
    bought[t] = 0;
    double L[S];
    memset(L, 0, sizeof L);
    const double *At = A + 3 * S * t, *Qt = Q + S * t;
    for (int s = 0; s < S; s++) {
      double z = mass[c][s];
      if (z <= 0) {
        continue;
      }
      int x = s / beliefs, b = s % beliefs, a = 0;
      if (At[S + s] > At[s]) {
        a = 1;
      }
      if (At[2 * S + s] > At[a * S + s]) {
        a = 2;
      }
      if (!a) {
        L[s] += z;
      } else {
        bought[t] += z;
        for (int o = 0; o < 2; o++) {
          int k = ((a - 1) * 2 + o) * beliefs + b;
          double u = z * m.answer_chance[k];
          L[x * beliefs + m.answer_cell[k]] += u * (1 - m.answer_weight[k]);
          L[x * beliefs + m.answer_cell[k] + 1] += u * m.answer_weight[k];
        }
      }
    }
    memset(mass[1 - c], 0, sizeof mass[0]);
    for (int b = 0; b < beliefs; b++) {
      int top = stocks - 1;
      double best = Qt[top * beliefs + b];
      int o[stocks];
      o[top] = top;
      for (int x = stocks - 2; x >= 0; x--) {
        if (Qt[x * beliefs + b] >= best) {
          best = Qt[x * beliefs + b];
          top = x;
        }
        o[x] = top;
      }
      for (int x = 0; x < stocks; x++) {
        double z = L[x * beliefs + b];
        if (z <= 0) {
          continue;
        }
        int y = o[x];
        for (int d = 0; d < demands; d++) {
          double u = z * m.q[b * demands + d], w = m.w[b * demands + d];
          int k = m.next_stock[y * demands + d] * beliefs + m.next_cell[b * demands + d];
          mass[1 - c][k] += u * (1 - w);
          mass[1 - c][k + 1] += u * w;
        }
      }
    }
    c = 1 - c;
  }
  return val;
}
