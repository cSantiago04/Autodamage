"""
report.py
Stage 4: a plain-English damage report for the car owner, written from the pipeline's
structured result (vehicle, damage -> part -> repair -> cost). Gemma only writes; it
never looks at the photo or decides anything, so it can't invent damage.

Safety check: every dollar amount in Gemma's text must be one of the amounts in the
estimate. If Gemma is unavailable, or it writes a dollar figure that isn't in the
estimate, a plain template report is returned instead.

Usage:
    from src.gemma.report import write_report
    text, source = write_report(pipeline.analyze_image(img, vin=...))   # source: "gemma" | "template"
"""

import re

from src.gemma.client import DEFAULT_MODEL, ask_text

ACTION_PLAIN = {
    "refinish only": "repaint (refinish)",
    "paintless dent repair": "paintless dent repair (pushing the dent out without repainting)",
    "repair and refinish": "body repair and repaint",
    "replace": "replacement",
    "repair": "repair (e.g. a tire plug or patch)",
}


def _money(x):
    return f"${x:,}"


def facts_from_result(result):
    """The facts the report may use, as plain data."""
    est = result["estimate"]
    v = result.get("vehicle")
    vehicle = None
    if v:
        vehicle = " ".join(str(x) for x in (v.get("year"), v.get("make"), v.get("model"), v.get("trim")) if x)
    repairs = []
    for li in est["line_items"]:
        part = " ".join(li["location"] + [li["part"].replace("_", " ")])
        repairs.append({
            "part": part,
            "damage": sorted(set(li["damage_types"])),
            "repair": li["action"],
            "cost": li["total"],
            "notes": li.get("notes", []),
        })
    return {
        "vehicle": vehicle,
        "vehicle_class": est["vehicle_class"],
        "repairs": repairs,
        "total": est["total"],
        "unpriced_damage_count": len(est.get("unpriced", [])),
        "labor_rate": est["assumptions"]["labor_rate_per_hour"],
        "collision_signs": any("collision" in d.get("action_basis", "") for d in result["damage"]),
    }


def allowed_amounts(facts):
    """Every dollar amount the report is allowed to mention."""
    amounts = set(facts["total"]) | set(facts["labor_rate"])
    for r in facts["repairs"]:
        amounts |= set(r["cost"])
    return amounts


def dollar_amounts(text):
    """Dollar amounts written in the text, as integers ("$1,250" -> 1250)."""
    return {int(m.replace(",", "")) for m in re.findall(r"\$\s?(\d[\d,]*)", text)}


def template_report(facts):
    lines = []
    car = facts["vehicle"] or "your vehicle"
    if not facts["repairs"]:
        return (f"No repairable damage was detected on {car} in this photo. If the car is damaged, try a "
                "clearer, closer photo of the damaged area.")
    lo, hi = facts["total"]
    lines.append(f"**Estimated repair cost for {car}: {_money(lo)} - {_money(hi)}.**")
    lines.append("")
    lines.append("What was found:")
    for r in facts["repairs"]:
        lines.append(f"- **{r['part'].capitalize()}** ({', '.join(r['damage'])}): likely needs "
                     f"{ACTION_PLAIN.get(r['repair'], r['repair'])}, about {_money(r['cost'][0])} - {_money(r['cost'][1])}.")
    if facts["collision_signs"]:
        lines.append("")
        lines.append("The photo shows signs of a real impact (broken lights or glass, or several separate damages), "
                     "so the estimate assumes the damaged panels need more than cosmetic work.")
    if facts["unpriced_damage_count"]:
        lines.append("")
        lines.append(f"{facts['unpriced_damage_count']} detected damage(s) couldn't be tied to a specific part and "
                     "aren't included in the total.")
    lines.append("")
    lines.append("This is a rough estimate from a photo. Shops will inspect for hidden damage behind panels, and prices "
                 "vary by region and parts (new original vs. aftermarket). Getting two or three quotes is a good way "
                 "to check you're being charged fairly.")
    return "\n".join(lines)


def _prompt(facts):
    repairs = "\n".join(
        f"- {r['part']}: {', '.join(r['damage'])} -> {r['repair']}, estimated {_money(r['cost'][0])} to {_money(r['cost'][1])}"
        + (f" (note: {'; '.join(r['notes'])})" if r["notes"] else "")
        for r in facts["repairs"])
    return f"""You are helping a car owner understand a damage estimate. Write a short report (120-200 words) in plain, friendly English.

FACTS (use only these; do not add any damage, parts, prices or numbers that are not listed):
Vehicle: {facts['vehicle'] or 'unknown (no VIN given)'}
Repairs:
{repairs}
Total estimated repair cost: {_money(facts['total'][0])} to {_money(facts['total'][1])}
Signs of a real collision in the photo: {'yes' if facts['collision_signs'] else 'no'}
Damage that could not be priced: {facts['unpriced_damage_count']}

Write:
1. One sentence summarizing the damage and the total range.
2. A short bullet list, one bullet per repair, explaining in everyday words what the repair means and its cost range.
3. Two or three practical questions the owner could ask a body shop (for example about original vs aftermarket parts, hidden damage, or paint blending).
4. One sentence saying this is a rough estimate from a photo and quotes from two or three shops are worth getting.

Only use dollar amounts that appear in the FACTS, written exactly as shown. Do not describe the damage as minor, cosmetic, severe or similar unless the FACTS say so; describe the repair instead. Do not use headings."""


def write_report(result, model=DEFAULT_MODEL):
    """Returns (markdown text, source) where source is "gemma" or "template"."""
    facts = facts_from_result(result)
    if not facts["repairs"]:
        return template_report(facts), "template"
    try:
        text = ask_text(_prompt(facts), model=model)
    except Exception:
        return template_report(facts), "template"
    if not text or not dollar_amounts(text) <= allowed_amounts(facts):
        return template_report(facts), "template"
    return text, "gemma"
