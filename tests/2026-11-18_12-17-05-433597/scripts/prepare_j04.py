from pathlib import Path
import sys

root = Path(sys.argv[1])

def replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"Expected one match for {old[:90]!r}")
    return text.replace(old, new, 1)

runner = root / "run_stage_j.py"
text = runner.read_text(encoding="utf-8")
text = replace_once(text, '''    promotion_ranking = next((ranking for ranking in rankings
                              if any(score["promoted"] and score["request"] == "r1"
                                     for score in ranking["scores"])), None)
    order_with_promotion = promotion_ranking["order"] if promotion_ranking else []
    others_pending = [
        score["block"] for score in (promotion_ranking["scores"] if promotion_ranking else [])
        if score["request"] != "r1"
    ]
    result = {"promoted": promoted, "promotion_order": order_with_promotion,
              "others_pending_at_promotion": others_pending}
''', '''    first_promotion = next((ranking for ranking in rankings
                            if any(score["promoted"] for score in ranking["scores"])), None)
    promoted_first = [score for score in (first_promotion["scores"] if first_promotion else [])
                      if score["promoted"]]
    order_with_promotion = first_promotion["order"] if first_promotion else []
    others_pending = [
        score["block"] for score in (first_promotion["scores"] if first_promotion else [])
        if not score["promoted"] and score["request"] != "r1"
    ]
    result = {"promoted": promoted, "promotion_order": order_with_promotion,
              "others_pending_at_promotion": others_pending, "rankings": rankings,
              "blocks": outcome["gate"]["blocks"],
              "decisions": outcome["gate"]["decisions"],
              "requests": outcome["requests"]}
''')
text = replace_once(text, '''        check_true("promotion_is_r1", all(score["request"] == "r1" for score in promoted)),
        check_true("promotion_at_front", order_with_promotion
                   and order_with_promotion[0] in {score["block"] for score in promoted}),
''', '''        check_true("first_promotion_is_r1", bool(promoted_first)
                   and all(score["request"] == "r1" for score in promoted_first)),
        check_true("promotions_at_front", bool(promoted_first)
                   and set(order_with_promotion[:len(promoted_first)])
                   == {score["block"] for score in promoted_first}),
''')
runner.write_text(text, encoding="utf-8")

verifier = root / "verify_stage_j.py"
text = verifier.read_text(encoding="utf-8")
text = replace_once(text, '''    promoted = j04["promoted"]
    v.check("j04_promoted", bool(promoted))
    v.check("j04_promoted_is_r1", all(item["request"] == "r1" for item in promoted))
    v.check("j04_age_beyond_cap", all(item["age_ns"] >= expectations["max_wait_ns"] for item in promoted))
''', '''    max_wait = expectations["max_wait_ns"]
    blocks = {block["id"]: block for block in j04["blocks"]}
    first_eligible = None
    for ranking in j04["rankings"]:
        ages = {score["block"]: ranking["at_ns"] - blocks[score["block"]]["arrival_ns"]
                for score in ranking["scores"]}
        eligible = {block for block, age in ages.items() if age >= max_wait}
        promoted = {score["block"] for score in ranking["scores"] if score["promoted"]}
        v.check(f"j04_age_and_promotion_at_{ranking['at_ns']}",
                promoted == eligible and all(score["age_ns"] == ages[score["block"]]
                                            for score in ranking["scores"]))
        v.check(f"j04_promotion_prefix_at_{ranking['at_ns']}",
                set(ranking["order"][:len(eligible)]) == eligible)
        if eligible and first_eligible is None:
            first_eligible = (ranking, eligible)

    v.check("j04_promotion_happened", first_eligible is not None)
    if first_eligible is not None:
        ranking, eligible = first_eligible
        v.check("j04_loose_request_promoted_first",
                {blocks[block]["request"] for block in eligible} == {"r1"})
        v.check("j04_competing_request_pending",
                any(score["request"] != "r1" and score["block"] not in eligible
                    for score in ranking["scores"]))
        later_grants = [item for item in j04["decisions"]
                        if item["granted"] and item["at_ns"] >= ranking["at_ns"]]
        v.check("j04_promotion_changes_actual_start_order",
                bool(later_grants) and later_grants[0]["block"] in eligible)
    v.check("j04_all_requests_finished",
            {item["id"] for item in j04["requests"] if item["state"] == "finished"}
            == {"r0", "r1", "r2"})
''')
verifier.write_text(text, encoding="utf-8")
