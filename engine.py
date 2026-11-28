"""Eight-deck baccarat math engine extracted from ApexSX.

Pure functions for the third-card tableau, published house edges, a
Fisher-Yates shoe simulator, rollover loss, and finite-bankroll martingale ruin.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass

DECKS = 8
CARDS = 416
RANKS = 13
COPIES = 32  # 8 decks × 4 suits

# Published ApexSX edges. These are the ledger figures, not a fit to one sample.
EDGE_BANKER = 0.010579
EDGE_PLAYER = 0.012351
EDGE_NO_COMMISSION = 0.014581
EDGE_TIE = 0.143596
EDGE_PAIR = 0.1036
TIE_RATE = 0.0952
BANKER_SIX_OF_HANDS = 0.0539
BANKER_SIX_OF_BANKER_WINS = 0.1175
# Decisive hands only. Ties push and do not advance a martingale step.
DECISIVE_BANKER = 0.5068
CUT_REMAINING = 14

# Banker draws on these player-third totals. None means the player stood.
BANKER_ON_THIRD = {
    0: set(range(10)),
    1: set(range(10)),
    2: set(range(10)),
    3: {0, 1, 2, 3, 4, 5, 6, 7, 9},
    4: {2, 3, 4, 5, 6, 7},
    5: {4, 5, 6, 7},
    6: {6, 7},
    7: set(),
}


def card_points(rank: int) -> int:
    return 0 if rank >= 9 else rank + 1


def total(cards: list[int]) -> int:
    return sum(card_points(c) for c in cards) % 10


def is_natural(player: int, banker: int) -> bool:
    return player >= 8 or banker >= 8


def player_draws(player_total: int, natural: bool) -> bool:
    return not natural and player_total <= 5


def banker_draws(banker_total: int, player_third: int | None, natural: bool) -> bool:
    """player_third is None when the player stands."""
    if natural or banker_total >= 8:
        return False
    if player_third is None:
        return banker_total <= 5
    return player_third in BANKER_ON_THIRD[banker_total]


def fisher_yates(cards: list[int], rng: random.Random) -> None:
    for i in range(len(cards) - 1, 0, -1):
        j = rng.randrange(i + 1)
        cards[i], cards[j] = cards[j], cards[i]


def new_shoe(rng: random.Random) -> list[int]:
    shoe = [rank for rank in range(RANKS) for _ in range(COPIES)]
    fisher_yates(shoe, rng)
    return shoe


def burn(shoe: list[int]) -> int:
    """Indicator card counts as 10 when its point is 0. That many cards leave the shoe."""
    indicator = shoe.pop()
    n = card_points(indicator) or 10
    for _ in range(n - 1):
        if shoe:
            shoe.pop()
    return n


@dataclass(frozen=True)
class Hand:
    player: tuple[int, ...]
    banker: tuple[int, ...]
    player_total: int
    banker_total: int
    winner: str  # "player" | "banker" | "tie"
    banker_six: bool
    player_pair: bool
    banker_pair: bool


def deal_hand(shoe: list[int]) -> Hand:
    player = [shoe.pop()]
    banker = [shoe.pop()]
    player.append(shoe.pop())
    banker.append(shoe.pop())
    pt = total(player)
    bt = total(banker)
    natural = is_natural(pt, bt)
    third: int | None = None
    if player_draws(pt, natural):
        third_rank = shoe.pop()
        player.append(third_rank)
        third = card_points(third_rank)
        pt = total(player)
    if banker_draws(bt, third, natural):
        banker.append(shoe.pop())
        bt = total(banker)
    if pt > bt:
        winner = "player"
    elif bt > pt:
        winner = "banker"
    else:
        winner = "tie"
    return Hand(
        tuple(player),
        tuple(banker),
        pt,
        bt,
        winner,
        winner == "banker" and bt == 6,
        player[0] == player[1],
        banker[0] == banker[1],
    )


def unit_pnl(hand: Hand) -> dict[str, float]:
    """Profit per 1 unit staked. A push returns 0."""
    if hand.winner == "tie":
        banker = player = 0.0
    elif hand.winner == "banker":
        banker = 0.95
        player = -1.0
    else:
        banker = -1.0
        player = 1.0
    if hand.winner == "tie":
        no_commission = 0.0
    elif hand.winner == "banker":
        no_commission = 0.5 if hand.banker_six else 1.0
    else:
        no_commission = -1.0
    tie = 8.0 if hand.winner == "tie" else -1.0
    pair = 11.0 if hand.player_pair else -1.0
    return {
        "banker": banker,
        "player": player,
        "no_commission": no_commission,
        "tie": tie,
        "pair": pair,
    }


def effective_turnover(hand: Hand, stake: float = 1.0) -> float:
    """Commission banker bet. Ties count 0. A banker win counts the 95% paid, not the face stake."""
    if hand.winner == "tie":
        return 0.0
    if hand.winner == "banker":
        return stake * 0.95
    return stake


def rollover(principal: float, bonus: float, multiple: float, edge: float = EDGE_BANKER) -> dict[str, float]:
    required = (principal + bonus) * multiple
    loss = required * edge
    return {
        "required_turnover": required,
        "expected_loss": loss,
        "expected_remainder": principal + bonus - loss,
    }


def martingale_capital(losses: int) -> int:
    """Units required to survive this many consecutive losses: 1+2+...+2^(n-1)."""
    return (1 << losses) - 1


def martingale_bust_probability(losses: int, lose_rate: float = 1 - DECISIVE_BANKER) -> float:
    """One sequence dies if the first `losses` decisive hands are all losses. Ties do not count."""
    return lose_rate**losses


def simulate(hands: int = 680_000, seed: int = 20261128) -> dict:
    rng = random.Random(seed)
    shoe = new_shoe(rng)
    burn(shoe)
    keys = ("banker", "player", "no_commission", "tie", "pair")
    pnl = {k: 0.0 for k in keys}
    counts = {"player": 0, "banker": 0, "tie": 0, "banker_six": 0, "player_pair": 0, "banker_pair": 0}
    turnover = 0.0
    dealt = 0
    shoes = 1
    # 8-step martingale, capital 255. A busted shoe stays busted.
    stake = 1
    ruined_shoes = 0
    shoe_ruined = False
    while dealt < hands:
        if len(shoe) <= CUT_REMAINING + 6:
            if shoe_ruined:
                ruined_shoes += 1
            shoes += 1
            shoe = new_shoe(rng)
            burn(shoe)
            stake = 1
            shoe_ruined = False
            continue
        hand = deal_hand(shoe)
        dealt += 1
        counts[hand.winner] += 1
        if hand.banker_six:
            counts["banker_six"] += 1
        if hand.player_pair:
            counts["player_pair"] += 1
        if hand.banker_pair:
            counts["banker_pair"] += 1
        row = unit_pnl(hand)
        for k in keys:
            pnl[k] += row[k]
        turnover += effective_turnover(hand)
        if not shoe_ruined and hand.winner != "tie":
            if hand.winner == "player":
                if stake >= 128:
                    shoe_ruined = True
                else:
                    stake *= 2
            else:
                stake = 1
    if shoe_ruined:
        ruined_shoes += 1
    edges = {k: -pnl[k] / dealt for k in keys}
    banker_wins = counts["banker"] or 1
    return {
        "hands": dealt,
        "shoes": shoes,
        "seed": seed,
        "rates": {k: counts[k] / dealt for k in counts},
        "banker_six_of_banker_wins": counts["banker_six"] / banker_wins,
        "house_edge": edges,
        "turnover_per_unit_stake": turnover / dealt,
        "hands_per_unit_rollover": dealt / turnover if turnover else None,
        "martingale_8_ruin_share_of_shoes": ruined_shoes / shoes if shoes else None,
    }


def theoretical() -> dict:
    eight = martingale_bust_probability(8)
    return {
        "decks": DECKS,
        "cards": CARDS,
        "edges": {
            "banker_5pct": EDGE_BANKER,
            "player": EDGE_PLAYER,
            "no_commission_banker": EDGE_NO_COMMISSION,
            "tie_8_to_1": EDGE_TIE,
            "pair_11_to_1": EDGE_PAIR,
        },
        "banker_six_share_of_hands": BANKER_SIX_OF_HANDS,
        "banker_six_share_of_banker_wins": BANKER_SIX_OF_BANKER_WINS,
        "tie_rate": TIE_RATE,
        "decisive_banker": DECISIVE_BANKER,
        "rollover_example": rollover(2000, 2000, 20),
        "bare_1x_example": rollover(2000, 0, 1),
        "martingale": {
            "decisive_loss_rate": 1 - DECISIVE_BANKER,
            "capital_units_for_8_losses": martingale_capital(8),
            "one_sequence_bust_probability": eight,
        },
    }


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="ApexSX eight-deck baccarat engine")
    parser.add_argument("--hands", type=int, default=680_000)
    parser.add_argument("--seed", type=int, default=20261128)
    parser.add_argument("--out", default="benchmarks.json")
    args = parser.parse_args()
    payload = {"theoretical": theoretical(), "simulation": simulate(args.hands, args.seed)}
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)
        fh.write("\n")
    sim = payload["simulation"]
    print(f"hands {sim['hands']} shoes {sim['shoes']}")
    for name, edge in sim["house_edge"].items():
        print(f"{name:16} {edge * 100:.3f}%")


if __name__ == "__main__":
    main()
