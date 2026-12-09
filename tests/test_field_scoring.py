from scripts.score_field import score


def test_score_excludes_outage_and_carry_in_and_counts_background():
    report = dict(start_epoch=100, duration_s=100, truncated=None, bad_lines=0,
                  covered_intervals=[[110, 140], [160, 199]],
                  transitions=[{"t": 115, "to": "RED"}, {"t": 141, "to": "RED"},
                               {"t": 170, "to": "RED"}])
    labels = [dict(kind=kind, start_s=a, end_s=b, drone="FPV", distance_m="50")
              for kind, a, b in [("background", 0, 17), ("flight", 17, 30),
                                  ("flight", 39, 47), ("flight", 68, 80)]]
    result = score(report, labels)
    assert result["monitored_background_s"] == 7
    assert result["red_onsets_in_background"] == 1
    assert result["flight_groups"][0] == dict(drone="FPV", distance_m="50", attempted=3,
                                              fully_monitored=2, red_within_5s=1)
