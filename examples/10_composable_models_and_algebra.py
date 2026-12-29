"""Composable @tw.model definitions, Distribution queries, symbolic algebra, and @tw.lift."""

from __future__ import annotations

import twofoil as tw


@tw.lift(domain_size=7)
def crit_tier(roll: int, *, bonus: int = 0) -> int:
    return min(6, (roll + bonus) // 3)


@tw.model
def dice(n: int, sides: int = 6):
    return sum(tw.iid(n, lambda: tw.die(sides)))


@tw.model
def combat_round(ac: int = 12):
    attack_roll = tw.die(20, name="d20")
    hit = attack_roll >= ac
    crit = attack_roll == 20
    base_dmg = dice(2, 6)  # Composes directly inside the active trace
    damage = tw.case(
        (crit, base_dmg + dice(2, 6)),
        (hit, base_dmg),
        default=0,
    )
    return {
        "hit": hit,
        "crit": crit,
        "damage": damage,
        "tier": crit_tier(attack_roll, bonus=1),
    }


@tw.model
def rolls(n: int):
    return tw.iid(n, lambda: tw.die(6))


def main() -> None:
    # 1. Composable @tw.model with structured dict outputs and exact Distribution
    rd = combat_round(ac=12)
    dmg = rd.select("damage").dist()
    print("=== Combat round damage distribution (AC 12) ===")
    print(dmg)
    print(f"P(hit)         = {rd.chance(lambda r: r['hit'])}")
    print(f"P(damage >= 8) = {dmg.at_least(8)}")
    print(f"E[damage | hit]= {rd.given(lambda r: r['hit']).expect('damage')}")
    print(f"Sample rounds  = {rd.sample(2, seed=42)}")
    print()

    # 2. Symbolic query algebra over 6^25 (~2.8e19) outcomes without joint materialization
    pool = rolls(25)
    p_100 = pool.chance(lambda xs: sum(xs) >= 100)
    p_110_given_100 = pool.given(lambda xs: sum(xs) >= 100).chance(lambda xs: sum(xs) >= 110)
    e_sum_given_100 = pool.given(lambda xs: sum(xs) >= 100).expect(sum)
    print("=== Symbolic query algebra on 25d6 (6^25 outcomes) ===")
    print(f"P(sum >= 100)               = {float(p_100):.6f} (exact {p_100.numerator}/{p_100.denominator})")
    print(f"P(sum >= 110 | sum >= 100)  = {float(p_110_given_100):.6f}")
    print(f"E[sum | sum >= 100]         = {float(e_sum_given_100):.6f}")


if __name__ == "__main__":
    main()
