"""
TSP（巡回セールスマン問題）ハンズオン
======================================

このファイルは、初学者向けに TSP を Python で体験するための単一ファイル教材です。

TSP とは？
---------
「いくつかの都市をすべて 1 回ずつ訪問し、最後に出発地点へ戻るとき、
移動距離が最も短くなる順番を探す問題」です。

このハンズオンで扱う内容
----------------------
1. 都市の座標から距離を計算する
2. ルート全体の距離を計算する
3. 全探索で「本当に最短のルート」を探す
4. 最近傍法で「そこそこ良いルート」を素早く作る
5. 2-opt 法でルートを少しずつ改善する

実行方法
--------
    python tsp_hands_on.py

ポイント
--------
全探索は都市数が増えると急激に遅くなります。
そのため、実務では「必ず最短」とは限らないが高速な近似解法もよく使います。
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import permutations
from math import sqrt
from typing import Iterable


# ---------------------------------------------------------------------------
# 1. データ構造
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class City:
    """都市を表すクラスです。

    dataclass を使うと、__init__ などの基本的な処理を Python が自動生成します。
    frozen=True にしているので、一度作った City の値は変更できません。
    今回のように「都市の座標は途中で変わらない」データに向いています。
    """

    name: str
    x: float
    y: float


# ハンズオン用の小さなサンプルデータです。
# 都市数が多いと全探索が遅くなるため、最初は 7 都市程度までがおすすめです。
# この座標は、最近傍法が少し遠回りし、2-opt で改善されるように選んであります。
CITIES = [
    City("A", 5, 9),
    City("B", 10, 8),
    City("C", 3, 2),
    City("D", 4, 6),
    City("E", 8, 2),
    City("F", 0, 10),
    City("G", 3, 4),
]


# ---------------------------------------------------------------------------
# 2. 距離計算
# ---------------------------------------------------------------------------


def distance(city1: City, city2: City) -> float:
    """2 つの都市の直線距離を返します。

    ここでは中学校で習う三平方の定理を使っています。

    例:
        city1 = (0, 0)
        city2 = (3, 4)
        距離 = sqrt((3 - 0)^2 + (4 - 0)^2) = 5
    """

    dx = city1.x - city2.x
    dy = city1.y - city2.y
    return sqrt(dx * dx + dy * dy)


def route_distance(route: list[City]) -> float:
    """ルート全体の距離を計算します。

    route は [A, B, C] のような都市リストです。
    TSP では最後に出発地点へ戻るので、距離は次の合計になります。

        A -> B
        B -> C
        C -> A

    この「最後に出発地点へ戻る」部分を忘れやすいので注意してください。
    """

    total = 0.0

    for i in range(len(route)):
        current_city = route[i]

        # i + 1 がリストの範囲を超えたら、% によって 0 番目へ戻ります。
        # 例: 都市が 6 個なら、最後の i は 5。 (5 + 1) % 6 = 0。
        next_city = route[(i + 1) % len(route)]

        total += distance(current_city, next_city)

    return total


def route_names(route: Iterable[City]) -> str:
    """ルートを表示しやすい文字列に変換します。

    [A, B, C] というルートなら、"A -> B -> C -> A" のように表示します。
    最後に出発地点へ戻ることがわかるよう、先頭の都市名を末尾にも付けます。
    """

    names = [city.name for city in route]
    return " -> ".join(names + [names[0]])


# ---------------------------------------------------------------------------
# 3. 全探索
# ---------------------------------------------------------------------------


def solve_by_brute_force(cities: list[City]) -> tuple[list[City], float]:
    """全探索で最短ルートを探します。

    全探索とは、考えられるすべての順番を試す方法です。
    小さい問題ではわかりやすく、正解も保証されます。

    ただし、都市数が増えると組み合わせが爆発的に増えます。
    たとえば 10 都市なら 9! = 362,880 通りです。

    出発地点を cities[0] に固定すると、同じ周回ルートを重複して調べにくくなります。
    """

    start = cities[0]
    other_cities = cities[1:]

    best_route: list[City] | None = None
    best_distance = float("inf")

    for order in permutations(other_cities):
        # start は固定し、残りの都市の並び順だけを変えます。
        route = [start, *order]
        total = route_distance(route)

        if total < best_distance:
            best_distance = total
            best_route = route

    # cities が空でない限り、best_route は必ず見つかります。
    # 型チェッカーに伝えるため、念のため assert を置いています。
    assert best_route is not None
    return best_route, best_distance


# ---------------------------------------------------------------------------
# 4. 最近傍法
# ---------------------------------------------------------------------------


def solve_by_nearest_neighbor(cities: list[City]) -> tuple[list[City], float]:
    """最近傍法でルートを作ります。

    最近傍法は、今いる都市から「まだ訪問していない都市のうち一番近い都市」へ
    移動し続けるシンプルな方法です。

    メリット:
        実装が簡単で速い

    デメリット:
        目先の近さだけで選ぶため、全体として最短とは限らない
    """

    start = cities[0]
    route = [start]

    # set を使うと「まだ訪問していない都市」を管理しやすくなります。
    # City は frozen=True の dataclass なので set に入れられます。
    unvisited = set(cities[1:])
    current_city = start

    while unvisited:
        nearest_city = min(
            unvisited,
            key=lambda city: distance(current_city, city),
        )

        route.append(nearest_city)
        unvisited.remove(nearest_city)
        current_city = nearest_city

    return route, route_distance(route)


# ---------------------------------------------------------------------------
# 5. 2-opt 法
# ---------------------------------------------------------------------------


def two_opt(route: list[City]) -> tuple[list[City], float]:
    """2-opt 法でルートを改善します。

    2-opt は、ルートの一部を反転させることで距離が短くなるかを試す方法です。

    例:
        A -> B -> C -> D -> A

    B と C のあたりを反転すると、

        A -> C -> B -> D -> A

    のような別ルートになります。

    このような入れ替えを何度も試し、距離が短くなる変更だけを採用します。
    """

    best_route = route[:]
    best_distance = route_distance(best_route)
    improved = True

    while improved:
        improved = False

        # i と j は「どこからどこまでを反転するか」を表します。
        # 端点をむやみに動かすと同じルートの重複が増えるため、範囲を少し絞ります。
        for i in range(1, len(best_route) - 1):
            for j in range(i + 1, len(best_route)):
                if j - i == 1:
                    # 隣同士を反転しても大きな意味がないのでスキップします。
                    continue

                new_route = best_route[:]

                # i から j - 1 までの区間を反転します。
                new_route[i:j] = reversed(best_route[i:j])

                new_distance = route_distance(new_route)

                if new_distance < best_distance:
                    best_route = new_route
                    best_distance = new_distance
                    improved = True

        # improved が True の場合は、改善後のルートでもう一度全パターンを試します。

    return best_route, best_distance


# ---------------------------------------------------------------------------
# 6. 表示用の関数
# ---------------------------------------------------------------------------


def print_result(title: str, route: list[City], total: float) -> None:
    """解法名、ルート、距離を見やすく表示します。"""

    print(f"\n[{title}]")
    print(f"ルート: {route_names(route)}")
    print(f"距離  : {total:.2f}")


def print_city_list(cities: list[City]) -> None:
    """今回使う都市一覧を表示します。"""

    print("都市一覧")
    print("--------")

    for city in cities:
        print(f"{city.name}: ({city.x}, {city.y})")


# ---------------------------------------------------------------------------
# 7. メイン処理
# ---------------------------------------------------------------------------


def main() -> None:
    """ハンズオンの入口です。

    Python では、このように main 関数に処理をまとめると読みやすくなります。
    """

    cities = CITIES

    print_city_list(cities)

    # 方法 1: 全探索
    # 小さい問題なら、全探索で「本当の最短ルート」を確認できます。
    brute_route, brute_total = solve_by_brute_force(cities)
    print_result("全探索: 必ず最短だが都市数が増えると遅い", brute_route, brute_total)

    # 方法 2: 最近傍法
    # 高速ですが、必ず最短になるとは限りません。
    nearest_route, nearest_total = solve_by_nearest_neighbor(cities)
    print_result("最近傍法: 速いが最短とは限らない", nearest_route, nearest_total)

    # 方法 3: 最近傍法 + 2-opt
    # 最近傍法で作ったルートを、2-opt で改善します。
    improved_route, improved_total = two_opt(nearest_route)
    print_result("最近傍法 + 2-opt: 近似解を改善する", improved_route, improved_total)

    # 最後に、全探索の結果と近似解の差を見ます。
    print("\n比較")
    print("----")
    print(f"最近傍法は全探索より {nearest_total - brute_total:.2f} 長い")
    print(f"2-opt 後は全探索より {improved_total - brute_total:.2f} 長い")

    # ハンズオン課題:
    # 1. CITIES に都市を 1 つ追加して、結果がどう変わるか確認してみましょう。
    # 2. 都市数を 8 個、9 個と増やして、全探索が遅くなる様子を観察しましょう。
    # 3. solve_by_nearest_neighbor の start を別の都市に変えるとどうなるでしょうか？
    # 4. 座標を実際の店舗や観光地に見立てて、自分だけの TSP を作ってみましょう。


# この書き方により、このファイルを直接実行したときだけ main() が動きます。
# 他のファイルから import した場合には main() は自動実行されません。
if __name__ == "__main__":
    main()
