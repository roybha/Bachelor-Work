// Угорський алгоритм

#include "assignment.hpp"
#include <algorithm>

// Основа - працює. коли рядків не більше ніж стовпців (n <= m)
// Повертає масив довжини n: до якого стовпця прив'язано кожен рядок.
// Індекси в допоміжних масивах починаються з 1 (так простіше записати алгоритм).

static std::vector<int> hungarian(const std::vector<std::vector<double>>& a, int n, int m){
    const double BIG = 1e18;

    std::vector<double> u(n + 1, 0.0); // "потенціали" рядків
    std::vector<double> v(m + 1, 0.0); // "потенціали" стовпців
    std::vector<int> p (m + 1, 0); // p[j] = який рядок зараз прив'язаний до стовпця j
    std::vector<int> way(m + 1, 0);     // допоміжний масив: звідки прийшли у стовпець j

    // Додаємо рядки по одному
    for (int i = 1; i <= n; i++){
        p[0] = i;
        int j0 = 0;
        std::vector<double> minv(m + 1, BIG);
        std::vector<bool> used(m + 1, false);

        // Шукаємо "збільшувальний шлях", поки не знайдемо вільний стовпець
        do {
            used[j0] = true;
            int i0 = p[j0];
            double delta = BIG;
            int j1 = 0;
            for (int j = 1; j <= m; j++) {
                if (used[j]) {
                    continue;
                }
                double cur = a[i0 - 1][j - 1] - u[i0] - v[j];
                if (cur < minv[j]) {
                    minv[j] = cur;
                    way[j] = j0;
                }
                if (minv[j] < delta) {
                    delta = minv[j];
                    j1 = j;
                }
            }
            for (int j = 0; j <= m; j++) {
                if (used[j]) {
                    u[p[j]] += delta;
                    v[j] -= delta;
                } else {
                    minv[j] -= delta;
                }
            }
            j0 = j1;
        } while (p[j0] != 0);

        // Переприв'язуємо пари вздовж знайденого шляху
        do {
            int j1 = way[j0];
            p[j0] = p[j1];
            j0 = j1;
        } while (j0 != 0);
    }
    // Перетворюємо "стовпець -> рядок" на "рядок -> стовпець"
    std::vector<int> row_to_col(n, -1);
    for (int j = 1; j <= m; j++) {
        if (p[j] != 0) {
            row_to_col[p[j] - 1] = j - 1;
        }
    }
    return row_to_col;
}


std::vector<int> solve_assignment(const std::vector<std::vector<double>>& cost,
                                  double max_cost) {
    int n = (int)cost.size();
    if (n == 0) {
        return std::vector<int>();
    }
    int m = (int)cost[0].size();
    if (m == 0) {
        return std::vector<int>(n, -1);  // стовпців немає: пар немає
    }

    // Усі ціни, що перевищують max_cost, замінюємо на max_cost
    // Тоді "погана" пара коштує так само, як "не брати пару зовсім", і її
    // вигідніше не брати. Після підбору такі пари відкинемо.
    std::vector<std::vector<double>> capped(n, std::vector<double>(m));
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < m; j++) {
            capped[i][j] = std::min(cost[i][j], max_cost);
        }
    }

    // Алгоритм вимагає n <= m. Якщо рядків більше, перевертаємо таблицю.
    std::vector<int> row_to_col(n, -1);
    if (n <= m) {
        row_to_col = hungarian(capped, n, m);
    } else {
        std::vector<std::vector<double>> flipped(m, std::vector<double>(n));
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < m; j++) {
                flipped[j][i] = capped[i][j];
            }
        }
        std::vector<int> col_to_row = hungarian(flipped, m, n);
        for (int j = 0; j < m; j++) {
            if (col_to_row[j] >= 0) {
                row_to_col[col_to_row[j]] = j;
            }
        }
    }

    // Відкидаємо занадто дорогі пари
    for (int i = 0; i < n; i++) {
        int j = row_to_col[i];
        if (j >= 0 && cost[i][j] > max_cost) {
            row_to_col[i] = -1;
        }
    }
    return row_to_col;
}
