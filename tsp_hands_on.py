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
6. tkinter の GUI でルートを視覚的に表示する

実行方法
--------
    python tsp_hands_on.py

GUI を開かずにコンソール出力だけ確認したい場合:

    python tsp_hands_on.py --no-gui

短時間で動作確認だけしたい場合:

    python tsp_hands_on.py --quick --no-gui

ポイント
--------
全探索は都市数が増えると急激に遅くなります。
そのため、実務では「必ず最短」とは限らないが高速な近似解法もよく使います。
"""

from __future__ import annotations

import sys
import threading
from dataclasses import dataclass
from itertools import permutations
from math import factorial, sqrt
from typing import Callable, Iterable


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


@dataclass(frozen=True)
class SolveResult:
    """1 つの解法の結果をまとめるクラスです。

    GUI とコンソール出力の両方で同じ結果を使いたいので、
    「タイトル」「ルート」「距離」「描画色」を 1 セットにしています。
    """

    title: str
    route: list[City]
    total: float
    color: str


# 全探索の進み具合を受け取る関数の型です。
# checked_count は「調べ終わったルート数」、total_count は「調べる予定の総ルート数」です。
ProgressCallback = Callable[[int, int, float], None]


# ハンズオン用のサンプルデータです。
# 全探索の重さを体験するため、あえて 12 都市にしています。
# 出発地点を固定しても (12 - 1)! = 39,916,800 通りを調べるため、PC によっては長時間かかります。
# 「だいたい 10 分くらい」を狙った規模ですが、実行時間は CPU 性能によって大きく変わります。
CITIES = [
    City("A", 5, 9),
    City("B", 10, 8),
    City("C", 3, 2),
    City("D", 4, 6),
    City("E", 8, 2),
    City("F", 0, 10),
    City("G", 3, 4),
    City("H", 11, 1),
    City("I", 6, 11),
    City("J", 13, 6),
    City("K", 1, 1),
    City("L", 9, 11),
]


# 動作確認用の小さなデータです。
# --quick を付けるとこちらを使うため、待ち時間なしで結果を確認できます。
QUICK_CITIES = CITIES[:7]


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


def solve_by_brute_force(
    cities: list[City],
    progress_callback: ProgressCallback | None = None,
    progress_interval: int = 10_000,
) -> tuple[list[City], float]:
    """全探索で最短ルートを探します。

    全探索とは、考えられるすべての順番を試す方法です。
    小さい問題ではわかりやすく、正解も保証されます。

    ただし、都市数が増えると組み合わせが爆発的に増えます。
    たとえば 10 都市なら 9! = 362,880 通りです。

    出発地点を cities[0] に固定すると、同じ周回ルートを重複して調べにくくなります。
    """

    start = cities[0]
    other_cities = cities[1:]

    total_count = factorial(len(other_cities))
    checked_count = 0
    best_route: list[City] | None = None
    best_distance = float("inf")

    for order in permutations(other_cities):
        # start は固定し、残りの都市の並び順だけを変えます。
        route = [start, *order]
        total = route_distance(route)
        checked_count += 1

        if total < best_distance:
            best_distance = total
            best_route = route

        # 全探索は時間がかかるので、一定回数ごとに進み具合を通知します。
        # 毎回通知すると逆に遅くなるため、progress_interval ごとにしています。
        if progress_callback is not None and checked_count % progress_interval == 0:
            progress_callback(checked_count, total_count, best_distance)

    if progress_callback is not None:
        progress_callback(checked_count, total_count, best_distance)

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


def solve_all(
    cities: list[City],
    progress_callback: ProgressCallback | None = None,
) -> list[SolveResult]:
    """3 つの解法をまとめて実行します。

    main 関数の中に全部の処理を書くこともできますが、
    「計算する部分」と「表示する部分」を分けると、後から GUI を追加しやすくなります。
    """

    # 方法 1: 全探索
    # 小さい問題なら、全探索で「本当の最短ルート」を確認できます。
    brute_route, brute_total = solve_by_brute_force(cities, progress_callback)

    # 方法 2: 最近傍法
    # 高速ですが、必ず最短になるとは限りません。
    nearest_route, nearest_total = solve_by_nearest_neighbor(cities)

    # 方法 3: 最近傍法 + 2-opt
    # 最近傍法で作ったルートを、2-opt で改善します。
    improved_route, improved_total = two_opt(nearest_route)

    return [
        SolveResult(
            "全探索: 必ず最短だが都市数が増えると遅い",
            brute_route,
            brute_total,
            "#1f77b4",
        ),
        SolveResult(
            "最近傍法: 速いが最短とは限らない",
            nearest_route,
            nearest_total,
            "#d62728",
        ),
        SolveResult(
            "最近傍法 + 2-opt: 近似解を改善する",
            improved_route,
            improved_total,
            "#2ca02c",
        ),
    ]


def print_solutions(results: list[SolveResult]) -> None:
    """解法ごとの結果と、全探索との差をコンソールに表示します。"""

    for result in results:
        print_result(result.title, result.route, result.total)

    # ここでは results[0] が全探索の結果である、という前提にしています。
    # 実務コードでは名前で探すなど、もう少し堅く書くこともあります。
    brute_total = results[0].total
    nearest_total = results[1].total
    improved_total = results[2].total

    print("\n比較")
    print("----")
    print(f"最近傍法は全探索より {nearest_total - brute_total:.2f} 長い")
    print(f"2-opt 後は全探索より {improved_total - brute_total:.2f} 長い")


def print_progress(checked_count: int, total_count: int, best_distance: float) -> None:
    """コンソール用の簡易プログレスバーを表示します。

    GUI を使わずに --no-gui で実行したときも、全探索が止まっていないことを確認できます。
    """

    bar_width = 30
    progress_rate = checked_count / total_count
    filled_width = int(bar_width * progress_rate)
    bar = "#" * filled_width + "-" * (bar_width - filled_width)
    percent = progress_rate * 100

    print(
        f"\r全探索中 [{bar}] {percent:6.2f}% "
        f"({checked_count:,}/{total_count:,}) "
        f"現在の最短距離: {best_distance:.2f}",
        end="",
        flush=True,
    )

    if checked_count == total_count:
        print()


# ---------------------------------------------------------------------------
# 7. GUI 表示
# ---------------------------------------------------------------------------


def city_to_screen(
    city: City,
    cities: list[City],
    width: int,
    height: int,
    padding: int,
) -> tuple[float, float]:
    """都市の座標を、Canvas に描画するための画面座標に変換します。

    CITIES の座標は「問題上の座標」です。
    tkinter の Canvas は左上が (0, 0) で、右に行くほど x が増え、下に行くほど y が増えます。

    そのまま描くと小さすぎたり上下が直感と逆になったりするため、
    この関数で次の調整をしています。

    1. 最小値と最大値を使って、画面サイズに合うように拡大する
    2. 端にくっつかないように padding 分の余白を入れる
    3. 数学のグラフに近い見た目になるよう、y 軸を上下反転する
    """

    min_x = min(c.x for c in cities)
    max_x = max(c.x for c in cities)
    min_y = min(c.y for c in cities)
    max_y = max(c.y for c in cities)

    # すべての都市の x や y が同じ場合でも 0 除算にならないようにします。
    x_range = max(max_x - min_x, 1)
    y_range = max(max_y - min_y, 1)

    drawable_width = width - padding * 2
    drawable_height = height - padding * 2

    screen_x = padding + (city.x - min_x) / x_range * drawable_width

    # Canvas は下方向が正の y なので、max_y から引くことで上下を反転します。
    screen_y = padding + (max_y - city.y) / y_range * drawable_height

    return screen_x, screen_y


def draw_route_on_canvas(
    canvas: object,
    cities: list[City],
    result: SolveResult,
    width: int,
    height: int,
) -> None:
    """Canvas に 1 つのルートを描画します。

    型ヒントを object にしているのは、tkinter をこの関数の外で遅延 import しているためです。
    初学者向けには少し不思議に見えるかもしれませんが、
    GUI が使えない環境でも計算部分だけは動かしやすくする工夫です。
    """

    padding = 70
    point_radius = 10

    canvas.delete("all")
    canvas.create_rectangle(0, 0, width, height, fill="#f8fafc", outline="")

    points = {
        city: city_to_screen(city, cities, width, height, padding)
        for city in cities
    }

    # ルートの線を描きます。
    # 最後の都市から最初の都市へ戻る線も必要なので、route + [route[0]] にしています。
    route_with_return = result.route + [result.route[0]]

    for current_city, next_city in zip(route_with_return, route_with_return[1:]):
        x1, y1 = points[current_city]
        x2, y2 = points[next_city]
        canvas.create_line(
            x1,
            y1,
            x2,
            y2,
            fill=result.color,
            width=4,
            arrow="last",
            arrowshape=(14, 18, 6),
        )

    # 都市の点とラベルを描きます。
    # 線より後に描くことで、都市名が線に隠れにくくなります。
    for city in cities:
        x, y = points[city]
        canvas.create_oval(
            x - point_radius,
            y - point_radius,
            x + point_radius,
            y + point_radius,
            fill="#ffffff",
            outline="#0f172a",
            width=2,
        )
        canvas.create_text(
            x,
            y,
            text=city.name,
            fill="#0f172a",
            font=("Arial", 11, "bold"),
        )
        canvas.create_text(
            x,
            y + 24,
            text=f"({city.x:g}, {city.y:g})",
            fill="#475569",
            font=("Arial", 9),
        )


def show_gui(cities: list[City]) -> None:
    """計算結果を GUI で視覚的に表示します。

    tkinter は Python に標準で付属する GUI ライブラリです。
    追加インストールなしで使いやすいため、ハンズオン教材に向いています。

    今回は全探索に時間がかかるため、ウィンドウを先に表示してから別スレッドで計算します。
    こうすると、計算中でもプログレスバーが更新され、画面が固まって見えにくくなります。
    """

    # GUI を使わずに計算だけ試したい環境もあるので、ここで import します。
    import tkinter as tk
    from tkinter import ttk

    width = 720
    height = 520

    root = tk.Tk()
    root.title("TSP ハンズオン - ルート可視化")
    root.geometry("1040x620")

    detail_text = tk.StringVar(value="全探索を開始しています...")
    progress_text = tk.StringVar(value="準備中")
    progress_value = tk.DoubleVar(value=0.0)

    root.columnconfigure(0, weight=1)
    root.columnconfigure(1, weight=0)
    root.rowconfigure(0, weight=1)

    canvas = tk.Canvas(root, width=width, height=height, highlightthickness=0)
    canvas.grid(row=0, column=0, padx=16, pady=16, sticky="nsew")

    side_frame = tk.Frame(root, padx=12, pady=16)
    side_frame.grid(row=0, column=1, sticky="ns")

    title_label = tk.Label(
        side_frame,
        text="計算状況",
        font=("Arial", 15, "bold"),
        anchor="w",
    )
    title_label.pack(fill="x", pady=(0, 12))

    progress_bar = ttk.Progressbar(
        side_frame,
        variable=progress_value,
        maximum=100,
        length=260,
    )
    progress_bar.pack(fill="x", pady=(0, 8))

    progress_label = tk.Label(
        side_frame,
        textvariable=progress_text,
        justify="left",
        anchor="w",
        width=34,
        font=("Arial", 10),
    )
    progress_label.pack(fill="x", pady=(0, 14))

    detail_label = tk.Label(
        side_frame,
        textvariable=detail_text,
        justify="left",
        anchor="w",
        width=34,
        font=("Arial", 10),
    )
    detail_label.pack(fill="x", pady=(0, 14))

    result_buttons: list[tk.Button] = []

    def select_result(result: SolveResult) -> None:
        """ボタンが押されたときに、表示するルートを切り替えます。"""

        detail_text.set(
            f"{result.title}\n\n"
            f"距離: {result.total:.2f}\n\n"
            f"ルート:\n{route_names(result.route)}"
        )
        draw_route_on_canvas(canvas, cities, result, width, height)

    def update_progress(checked_count: int, total_count: int, best_distance: float) -> None:
        """ワーカースレッドから呼ばれ、GUI スレッドに進捗更新を依頼します。"""

        percent = checked_count / total_count * 100

        def apply_update() -> None:
            progress_value.set(percent)
            progress_text.set(
                f"全探索中: {percent:5.2f}%\n"
                f"{checked_count:,} / {total_count:,} 通り\n"
                f"現在の最短距離: {best_distance:.2f}"
            )

        root.after(0, apply_update)

    def show_results(results: list[SolveResult]) -> None:
        """計算完了後、解法選択ボタンを表示します。"""

        progress_value.set(100)
        progress_text.set("計算完了")

        tk.Label(
            side_frame,
            text="解法を選択",
            font=("Arial", 13, "bold"),
            anchor="w",
        ).pack(fill="x", pady=(8, 8))

        for result in results:
            button = tk.Button(
                side_frame,
                text=result.title,
                command=lambda r=result: select_result(r),
                bg=result.color,
                fg="#ffffff",
                activebackground=result.color,
                activeforeground="#ffffff",
                relief="raised",
                padx=10,
                pady=8,
                wraplength=250,
                justify="left",
            )
            button.pack(fill="x", pady=4)
            result_buttons.append(button)

        select_result(results[0])

    def show_error(error: Exception) -> None:
        """計算中にエラーが起きた場合、画面に理由を表示します。"""

        progress_text.set("計算中にエラーが発生しました")
        detail_text.set(str(error))

    def run_solver() -> None:
        """重い計算を GUI とは別スレッドで実行します。"""

        try:
            results = solve_all(cities, update_progress)
        except Exception as error:
            root.after(0, lambda: show_error(error))
            return

        # コンソールにも結果を出しておくと、授業中の説明に使いやすくなります。
        print_solutions(results)
        root.after(0, lambda: show_results(results))

    # 最初は都市だけ描いて、これからルートが計算されることを示します。
    canvas.create_rectangle(0, 0, width, height, fill="#f8fafc", outline="")
    for city in cities:
        x, y = city_to_screen(city, cities, width, height, 70)
        canvas.create_oval(x - 10, y - 10, x + 10, y + 10, fill="#ffffff", outline="#0f172a", width=2)
        canvas.create_text(x, y, text=city.name, fill="#0f172a", font=("Arial", 11, "bold"))

    close_button = tk.Button(side_frame, text="閉じる", command=root.destroy)
    close_button.pack(fill="x", pady=(18, 0))

    worker = threading.Thread(target=run_solver, daemon=True)
    worker.start()

    root.mainloop()


# ---------------------------------------------------------------------------
# 8. メイン処理
# ---------------------------------------------------------------------------


def main() -> None:
    """ハンズオンの入口です。

    Python では、このように main 関数に処理をまとめると読みやすくなります。
    """

    # 通常は 12 都市の重いデータを使います。
    # 動作確認だけをしたい場合は --quick を付けると、短時間で終わる 7 都市版になります。
    cities = QUICK_CITIES if "--quick" in sys.argv else CITIES

    print_city_list(cities)

    # GUI が使える環境では、結果をウィンドウでも確認できます。
    # 自動テストやターミナルだけで確認したい場合は、--no-gui を付けて実行します。
    if "--no-gui" in sys.argv:
        results = solve_all(cities, print_progress)
        print_solutions(results)
    else:
        try:
            show_gui(cities)
        except Exception as error:
            print("\nGUI を起動できませんでした。")
            print("理由:")
            print(f"  {error}")
            print("\n対処方法:")
            print("  1. tkinter 付きの Python をインストールしてください。")
            print("  2. Windows では python.org の Python を入れるのが簡単です。")
            print("  3. GUI が不要な場合は --no-gui を付けて実行してください。")

    # ハンズオン課題:
    # 1. CITIES に都市を 1 つ追加して、結果がどう変わるか確認してみましょう。
    # 2. 都市数を 8 個、9 個と増やして、全探索が遅くなる様子を観察しましょう。
    # 3. solve_by_nearest_neighbor の start を別の都市に変えるとどうなるでしょうか？
    # 4. GUI の色や線の太さを変えて、見た目を自分好みにしてみましょう。
    # 5. 座標を実際の店舗や観光地に見立てて、自分だけの TSP を作ってみましょう。


# この書き方により、このファイルを直接実行したときだけ main() が動きます。
# 他のファイルから import した場合には main() は自動実行されません。
if __name__ == "__main__":
    main()
