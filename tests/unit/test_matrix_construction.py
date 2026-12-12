"""Level 1 — Unit tests: Matrix construction.

Fast, isolated validation of NFL transition matrix construction.
"""
import numpy as np
import pytest

from representation.nfl.builder import (
    NFLTransitionBuilder,
    _map_destination,
    build_validity_mask,
    ABSORBING_FG,
    ABSORBING_TD,
    ABSORBING_TO,
    ABSORBING_PUNT,
    N_STATES,
    N_CONTEXTS,
)
from representation.nfl.extractor import NFLExtractedGame, NFLEvent
from representation.nfl.extractor import context_index


def _make_event(src, dst, switch, own_pts, opp_pts, remaining, lead, home_off=True, play_type="pass"):
    return NFLEvent(
        game_id="g1", week=1, half=1, play_id=1.0, next_play_id=None,
        offense="A", defense="B", home_offense=home_off,
        source=src, destination=dst, switch=switch,
        own_points=own_pts, opponent_points=opp_pts,
        elapsed=30.0, remaining=remaining, lead=lead, play_type=play_type, raw_rows=1,
    )


def test_validity_mask():
    mask = build_validity_mask()
    assert mask.shape == (N_STATES, N_STATES)
    assert mask[ABSORBING_FG, ABSORBING_FG]
    assert not mask[ABSORBING_FG, 0]


def test_builder_produces_correct_shape():
    events = [
        _make_event(16, 17, False, 0, 0, 1200, 0),
        _make_event(17, 18, False, 0, 0, 1150, 0),
        _make_event(18, -1, True, 3, 0, 1100, 0),  # half-ending FG -> -1 -> skipped
        _make_event(16, 34, False, 7, 0, 600, 0),  # mid-half TD -> ABSORBING_TD
    ]
    game = NFLExtractedGame(
        game_id="g1", week=1, date="2024-01-01", home="A", away="B",
        events=events, starts=[], regulation=(0, 0), final=(0, 0), overtime=False,
    )
    builder = NFLTransitionBuilder()
    table = builder.build([game])
    assert table.keys
    for key, matrix in table.matrices.items():
        assert matrix.shape == (N_CONTEXTS, N_STATES, N_STATES)
        for c in range(N_CONTEXTS):
            for s in range(N_STATES):
                row = matrix[c, s]
                if row.sum() > 0:
                    assert abs(row.sum() - 1.0) < 1e-6
        for s in (ABSORBING_FG, ABSORBING_TD, ABSORBING_TO, ABSORBING_PUNT):
            assert matrix[0, s, s] == 1.0
    # Mid-half TD observed only for home team (offense="A")
    home_matrix = table.matrices[("A", "g1")]
    assert home_matrix[1, 16, ABSORBING_TD] > 0


def test_edge_case_mappings():
    cases = [
        ("fg", 3, 0, ABSORBING_FG, 3, 0),
        ("td_no_pat", 6, 0, ABSORBING_TD, 6, 0),
        ("td_pat", 7, 0, ABSORBING_TD, 7, 0),
        ("td_2pc", 8, 0, ABSORBING_TD, 8, 0),
        ("safety", 0, 2, ABSORBING_TO, 0, 0),
        ("def_td", 0, 7, ABSORBING_TO, 0, 7),
        ("punt", 0, 0, ABSORBING_PUNT, 0, 0),
        ("turnover", 0, 0, ABSORBING_TO, 0, 0),
    ]
    for label, own, opp, expected_dst, expected_own, expected_opp in cases:
        remaining = 600.0
        lead = 0
        if label == "punt":
            dst = 25
            play_type = "punt"
        elif label == "turnover":
            dst = 20
            play_type = "pass"
        else:
            dst = 34
            play_type = "pass"
        evt = _make_event(16, dst, label == "turnover", own, opp, remaining, lead, play_type=play_type)
        actual = _map_destination(evt)
        assert actual == expected_dst, f"{label}: expected {expected_dst}, got {actual}"

    # Verify point-value storage in model via builder
    events = [
        NFLEvent(
            game_id="g1", week=1, half=1, play_id=float(i + 1), next_play_id=None,
            offense="A", defense="B", home_offense=True,
            source=16 + i, destination=34, switch=False,
            own_points=own_pts, opponent_points=opp_pts,
            elapsed=30.0, remaining=rem, lead=0, play_type="pass", raw_rows=1,
        )
        for i, (own_pts, opp_pts, rem) in enumerate([
            (3, 0, 600.0),   # FG
            (7, 0, 500.0),   # TD
            (0, 2, 400.0),   # safety
            (0, 0, 300.0),   # turnover
        ])
    ]
    game = NFLExtractedGame(
        game_id="g1", week=1, date="2024-01-01", home="A", away="B",
        events=events, starts=[], regulation=(0, 0), final=(0, 0), overtime=False,
    )
    builder = NFLTransitionBuilder()
    table = builder.build([game])
    home_pts = table.point_values[("A", "g1")]
    home_own, home_opp = home_pts

    ctx = context_index(600.0, 0)
    assert home_own[ctx, 16, ABSORBING_FG] == 3.0
    assert home_opp[ctx, 16, ABSORBING_FG] == 0.0

    ctx = context_index(500.0, 0)
    assert home_own[ctx, 17, ABSORBING_TD] == 7.0
    assert home_opp[ctx, 17, ABSORBING_TD] == 0.0

    ctx = context_index(400.0, 0)
    # Safety: I11 says not modeled -> 0 points both sides
    assert home_own[ctx, 18, ABSORBING_TO] == 0.0
    assert home_opp[ctx, 18, ABSORBING_TO] == 0.0

    ctx = context_index(300.0, 0)
    assert home_own[ctx, 19, ABSORBING_TO] == 0.0
    assert home_opp[ctx, 19, ABSORBING_TO] == 0.0

    # Punt
    punt_event = _make_event(20, 25, False, 0, 0, 200, 0, play_type="punt")
    game2 = NFLExtractedGame(
        game_id="g2", week=1, date="2024-01-01", home="A", away="B",
        events=[punt_event], starts=[], regulation=(0, 0), final=(0, 0), overtime=False,
    )
    table2 = builder.build([game2])
    home_pts2 = table2.point_values[("A", "g2")]
    ctx = context_index(200.0, 0)
    assert home_pts2[0][ctx, 20, ABSORBING_PUNT] == 0.0
    assert home_pts2[1][ctx, 20, ABSORBING_PUNT] == 0.0

    # Defensive TD: opponent_points > 0 on offense possession -> I11: not modeled
    def_td_event = _make_event(23, 24, True, 0, 7, 400, 0)
    game_def_td = NFLExtractedGame(
        game_id="g_def_td", week=1, date="2024-01-01", home="A", away="B",
        events=[def_td_event], starts=[], regulation=(0, 0), final=(0, 0), overtime=False,
    )
    table_def_td = builder.build([game_def_td])
    def_td_pts = table_def_td.point_values[("A", "g_def_td")]
    ctx = context_index(400.0, 0)
    assert def_td_pts[0][ctx, 23, ABSORBING_TO] == 0.0
    assert def_td_pts[1][ctx, 23, ABSORBING_TO] == 0.0
