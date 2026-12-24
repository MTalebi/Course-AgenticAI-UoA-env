"""Filler documents for the retrieval lesson (test set T7, Session 11).

The Mini Design Guide is ten pages. Retrieval only starts to pay when the guide
sits inside a larger collection, so this module writes the rest of the
collection: design criteria of other fictitious projects, specification
sections, and meeting notes. Everything is written by code from clause
templates. No language model wrote any of it, and no name in it is real.

The fillers are near misses on purpose. They talk about the same things as the
guide (mezzanine deflection limits, live loads by use, importance categories,
camber, column guards) with other values. On the facts that the guide questions
ask for, the value pools below leave out the guide's own value, so an answer
that carries a filler's value can be told apart from the right one.

Teaching text: none of these values may be used for design.
"""

from __future__ import annotations

import random
from pathlib import Path

WORDS_PER_PAGE = 500
SEED = 789
GUIDE_FILE = Path(__file__).parent / "mini_design_guide.md"

# ------------------------------------------------------------ fictitious names

PLACE_A = ["Kestrel", "Marrow", "Pinder", "Quill", "Sable", "Thistle", "Umber", "Vesper", "Wren",
           "Yarrow", "Alder", "Bracken", "Cinder", "Dunmore", "Elk", "Fennel", "Garnet", "Heron",
           "Ibis", "Juniper", "Larkspur", "Merrow", "Nettle", "Osprey"]
PLACE_B = ["Fork", "Creek", "Hollow", "Landing", "Crossing", "Flats", "Bend", "Gate", "Reach",
           "Point", "Meadow", "Quarry", "Siding", "Junction", "Narrows", "Heights"]
FACILITY = ["Cold Storage Depot", "Parcel Hub", "Regional Warehouse", "Fulfillment Building",
            "Cross-Dock Terminal", "Parts Distribution Building", "Grocery Distribution Building",
            "Returns Processing Building", "Records Storage Building", "Bulk Goods Warehouse"]
OWNER_TAIL = ["Freight", "Supply", "Storage Partners", "Cartage", "Provisions", "Wholesale", "Haulage"]
FIRST = ["Imre", "Odalys", "Bertrand", "Sunniva", "Callum", "Ngozi", "Petra", "Rustam", "Leocadia",
         "Anselm", "Mireille", "Tobias", "Yevgenia", "Desmond", "Kalinda", "Florian"]
LAST = ["Vandermolen", "Okonjo-Reyes", "Pethybridge", "Szarka", "Lindqvist-Amadi", "Tranmere",
        "Abernathy-Cho", "Delacroix-Munn", "Fairweather", "Gruber-Osei", "Halloran", "Iwasaki-Bell"]
ROLES = ["the owner's representative", "the structural engineer", "the architect", "the rack supplier",
         "the steel fabricator", "the general contractor", "the mechanical engineer"]
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September",
          "October", "November", "December"]


def _project(index: int, rng: random.Random) -> dict:
    """A fictitious project. The index makes the code and the name unique."""
    a = PLACE_A[index % len(PLACE_A)]
    b = PLACE_B[(index // len(PLACE_A) + index) % len(PLACE_B)]
    phase = index // (len(PLACE_A) * len(PLACE_B)) + 1
    facility = rng.choice(FACILITY)
    name = f"{a} {b} {facility}" + (f", Phase {phase + 1}" if phase > 1 else "")
    return {
        "code": f"D{index + 1:04d}",
        "name": name,
        "owner": f"{a} {b} {rng.choice(OWNER_TAIL)}",
    }


def _person(rng: random.Random) -> str:
    return f"{rng.choice(FIRST)} {rng.choice(LAST)}"


# -------------------------------------------- criteria of other projects
# Each template: (section, title, [phrasings]). A phrasing is a format string;
# its slots are filled from _criteria_values. Pools that leave out the guide's
# own value are marked "not the guide's".

USE_ROWS = ["Residential", "Office", "Classroom", "Assembly", "Retail", "Corridor or exit",
            "Light storage", "Heavy storage", "Mechanical room", "Parking for cars", "Roof without access"]
USE_POOLS = [  # not the guide's: 1.9, 2.4, 2.4, 4.8, 4.8, 4.8, 4.8, 7.2, 3.6, 2.4, 1.0
    [1.5, 2.0, 2.2], [2.0, 2.5, 2.9, 3.0], [2.0, 2.9, 3.0], [4.0, 5.0, 6.0], [4.0, 5.0, 6.0],
    [4.0, 5.0, 6.0], [4.0, 5.0, 6.0, 6.5], [8.0, 9.6, 10.0, 12.0], [3.0, 4.0, 5.0, 6.0],
    [2.0, 2.5, 3.0], [0.5, 0.75, 1.2, 1.5],
]


def _criteria_values(rng: random.Random) -> dict:
    c = rng.choice
    return {
        "length": c([72, 84, 108, 120, 144, 180, 210]), "width": c([48, 60, 72, 84, 90, 108]),
        "clear": c([8.5, 9.0, 9.8, 10.5, 12.2, 13.0]), "grid_a": c([9, 10, 11, 13, 15]),
        "grid_b": c([12.5, 13, 15, 16, 18]), "mezz_h": c([3.6, 4.0, 4.5, 4.8, 5.5, 6.0]),
        "conflict_days": c([3, 7, 14]),                       # not the guide's 5
        "form": c(["DV-1", "RFD-3", "Form 14", "CR-7", "VR-2"]),  # not the guide's DR-2
        "answer_days": c([5, 15, 20]),                        # not the guide's 10
        "life": c([40, 50, 75, 100]),                         # not the guide's 60
        "category": c(["S1 (Storage)", "K3 (Cold chain)", "T2 (Terminal)", "R1 (Records)", "G4 (General)"]),
        "imp_factor": c(["1.05", "1.15", "1.20", "1.25"]),    # not the guide's 1.10
        "fy": c([300, 345, 380]), "fy_plate": c([250, 260, 350]),
        "rebar": c([420, 500]),
        "height_limit": c([1.8, 2.0, 2.7, 3.0]),              # not the guide's 2.4
        "seats": c([8, 10, 20, 25]),                          # not the guide's 12
        "point_load": c([4.5, 7, 11, 13]),                    # not the guide's 9
        "patch": c([200, 250, 400]),
        "reduction_area": c([40, 60, 80]),
        "post": c([48, 55, 70, 85]),                          # not the guide's 62
        "plate": c([100, 150, 200]),
        "floor_live": c([300, 360, 480, 500]),                # not the guide's 400
        "floor_total": c([240, 250, 300]),                    # not the guide's 270
        "mezz_live": c([300, 360, 400, 480, 500, 600]),       # not the guide's 450
        "roof": c([180, 240, 300]),                           # not the guide's 260
        "roof_hung": c([360, 400]),                           # not the guide's 320
        "drift": c([300, 400, 500, 600]),                     # not the guide's 440
        "drift_mezz": c([450, 480, 600]),                     # not the guide's 520
        "hz_office": c(["4.5", "6.0", "8.0"]),                # not the guide's 5.5
        "hz_mezz": c(["3.0", "3.5", "5.0"]),                  # not the guide's 4.0
        "camber_span": c([8, 10, 11, 12]),                    # not the guide's 9.5
        "camber_pct": c([60, 75, 100]),                       # not the guide's 80
        "min_depth": c([200, 310, 360]),                      # not the guide's 250
        "hss": c([127, 178, 203]), "wall": c(["4.8", "8.0", "9.5"]),
        "splice": c(["0.9", "1.2", "1.5"]),                   # not the guide's 1.1
        "bolts": c(["two", "four"]),                          # not the guide's three
        "bolt_dia": c([22, 24]), "min_shear": c([50, 80, 100]),  # not the guide's 20 and 65
        "base": c([19, 25, 32]), "rod": c([20, 30]), "grout": c([25, 50]),
        "impact": c([30, 36, 50, 60]),                        # not the guide's 45
        "impact_h": c(["0.6", "0.75", "1.0", "1.2"]),         # not the guide's 0.9
        "aisle": c(["1.0", "2.0", "2.5"]),
        "cover_in": c([40, 50]), "cover_dock": c([60, 65]), "cover_earth": c([75, 90, 100]),
        "stirrup_s": c([200, 250, 300]),                      # not the guide's 240
        "bar_max": c(["20M", "30M"]), "narrow": c([300, 400]),
        "slab_wh": c([150, 175, 200, 225, 250]), "slab_off": c([100, 125, 150]),
        "joint": c(["3.6", "4.5", "5.0", "6.0"]),             # not the guide's 4.2
        "lap": c([40, 50, 55, 60]),                           # not the guide's 46
        "opening": c([250, 300, 450, 600]),                   # not the guide's 350
        "guard": c(["1,070", "1,100", "1,200"]), "guard_load": c(["0.75", "1.0", "1.5"]),
        "toe": c([100, 150]),
        "stair_w": c(["1,100", "1,400", "1,500"]), "stairs": c(["two", "four"]),
        "travel": c([25, 30, 45]),                            # not the guide's 28
        "fire": c(["1 hour", "1.5 hours", "2 hours"]),
        "bearing": c([150, 200, 250, 300]),
        "crane": c([600, 800, 1000]), "crane_t": c([5, 10, 16]),
    }


CRITERIA = [
    (1, "Purpose", [
        "This document gives the structural design criteria of {owner} for the {name}. It lists the loads, limits, and details that the owner asks for in addition to the usual practice of the engineer's office.",
        "These criteria are issued by {owner} to the engineer of the {name}. They state what the owner requires where it differs from the engineer's standard practice.",
    ]),
    (1, "The building", [
        "The building is {length} m by {width} m in plan with a clear height of {clear} m. Its column grid is {grid_a} m by {grid_b} m. A storage mezzanine stands inside it with its floor {mezz_h} m above the slab on grade.",
        "The warehouse measures {length} m by {width} m, on a grid of {grid_a} m by {grid_b} m, with {clear} m clear under the roof framing. The mezzanine floor is {mezz_h} m above the warehouse slab.",
    ]),
    (1, "Order of precedence", [
        "Where these criteria and the drawings disagree, the engineer reports the conflict in writing within {conflict_days} working days and does not proceed with the item.",
        "A conflict between this document and the drawings is reported to the owner in writing within {conflict_days} working days.",
    ]),
    (1, "Requests to deviate", [
        "A request to deviate from a clause is made on {form}. The owner answers within {answer_days} working days. A request without a written answer is not approved.",
        "Deviations are requested on {form} and are answered by the owner within {answer_days} working days.",
    ]),
    (2, "Design life", [
        "The structure is designed for a service life of {life} years.",
        "The design service life of the building structure is {life} years; replaceable items are listed with their intervals.",
    ]),
    (2, "Importance category", [
        "The owner assigns the building to Importance Category {category}. For this category snow and wind loads are multiplied by {imp_factor} before they enter a load combination. Dead and live loads are not multiplied.",
        "The building is in the owner's Importance Category {category}: a factor of {imp_factor} applies to snow and wind loads, and 1.00 to dead and live loads.",
    ]),
    (2, "Structural steel", [
        "Rolled shapes have a specified yield strength of {fy} MPa and plates of {fy_plate} MPa. The modulus of elasticity is 200,000 MPa.",
        "The specified yield strength is {fy} MPa for W shapes and hollow sections and {fy_plate} MPa for plates and angles.",
    ]),
    (2, "Reinforcing steel", [
        "Reinforcing bars have a specified yield strength of {rebar} MPa. A grade that is not stated in a request is taken as {rebar} MPa and listed as an assumption.",
    ]),
    (3, "Uses and live loads", ["{use_table}"]),
    (3, "Choosing the use", [
        "The use of a floor area is chosen from what the floor carries. Goods placed by hand to a height of not more than {height_limit} m are light storage; goods on pallets or stored higher are heavy storage. A meeting room with seats for more than {seats} persons is assembly. Where the description does not allow a choice, the engineer asks the owner.",
        "Storage is light storage up to a stored height of {height_limit} m and heavy storage above it or on pallets. Meeting rooms for up to {seats} persons are office; larger ones are assembly. A description that does not allow a choice is returned to the owner.",
    ]),
    (3, "Concentrated load on the mezzanine", [
        "Mezzanine floor members are also checked for a concentrated live load of {point_load} kN on an area of {patch} mm by {patch} mm, not applied together with the uniform live load.",
        "A concentrated live load of {point_load} kN on {patch} mm by {patch} mm is applied anywhere on the mezzanine floor as a separate check.",
    ]),
    (3, "Load combinations", [
        "Load combinations are taken from the building code in force, with the factor of the importance category of this document applied to snow and wind.",
        "The engineer uses the load combinations of the building code in force. This document adds none.",
    ]),
    (3, "Reduction of live load", [
        "The live load may be reduced for columns that carry more than {reduction_area} square meters of office floor, as the building code allows. No reduction is taken for storage areas.",
        "A live load reduction is permitted only for members that carry more than {reduction_area} square meters of floor other than storage.",
    ]),
    (3, "Rack post loads", [
        "The slab on grade is designed for rack posts of {post} kN each on base plates of {plate} mm by {plate} mm.",
        "Rack post loads of {post} kN on {plate} mm square base plates are used for the design of the warehouse slab.",
    ]),
    (4, "Deflection of floor members", [
        "The deflection of a floor member under live load is not more than span/{floor_live}, and under dead load plus live load not more than span/{floor_total}.",
        "Floor beams and girders are limited to a live load deflection of span/{floor_live} and a total deflection of span/{floor_total}.",
    ]),
    (4, "Deflection of storage mezzanine members", [
        "For a floor member of a storage mezzanine, the deflection under live load is not more than span/{mezz_live}.",
        "The live load deflection limit for members of the storage mezzanine is span/{mezz_live}.",
        "Storage mezzanine beams and girders are limited to span/{mezz_live} under live load, as agreed with the shelving supplier.",
    ]),
    (4, "Deflection of roof members", [
        "The deflection of a roof member under snow load is not more than span/{roof}; where it carries suspended equipment the limit is span/{roof_hung}.",
    ]),
    (4, "Lateral drift", [
        "Under specified wind load the drift of a story is not more than the story height divided by {drift}. For the mezzanine the limit is its floor height divided by {drift_mezz}.",
        "Story drift under wind is limited to height/{drift}, and the drift of the mezzanine to height/{drift_mezz}.",
    ]),
    (4, "Floor vibration", [
        "The lowest natural frequency of an office floor bay is not less than {hz_office} Hz, and of a mezzanine bay not less than {hz_mezz} Hz.",
    ]),
    (4, "Crane runway beams", [
        "The vertical deflection of a crane runway beam under the wheel loads of the {crane_t} tonne crane is not more than span/{crane}.",
        "Runway beams of the {crane_t} tonne bridge crane are limited to a vertical deflection of span/{crane}.",
    ]),
    (5, "Camber", [
        "A steel floor beam with a span of more than {camber_span} m is cambered for {camber_pct} percent of its dead load deflection. A cambered beam still meets the deflection limits of this document.",
        "Beams and girders spanning more than {camber_span} m are cambered for {camber_pct} percent of the dead load deflection.",
    ]),
    (5, "Smallest members", [
        "A mezzanine floor beam is not shallower than {min_depth} mm nominal depth. A hollow section column is not smaller than {hss} mm square with a wall of {wall} mm.",
    ]),
    (5, "Column splices", [
        "Column splices are placed {splice} m above the finished floor.",
    ]),
    (5, "Beam connections", [
        "Each beam end connection has at least {bolts} bolts of {bolt_dia} mm diameter and is designed for not less than {min_shear} kN.",
        "Beam end connections are designed for the factored shear and for at least {min_shear} kN, with not fewer than {bolts} bolts of {bolt_dia} mm diameter.",
    ]),
    (5, "Column bases", [
        "A column base plate is not thinner than {base} mm and has four anchor rods of at least {rod} mm diameter on {grout} mm of grout.",
    ]),
    (5, "Protection of columns against impact", [
        "A column within {aisle} m of a forklift aisle is designed for a horizontal load of {impact} kN applied {impact_h} m above the floor.",
        "Columns beside forklift aisles (within {aisle} m) resist an impact load of {impact} kN at {impact_h} m above the floor as a separate load case.",
    ]),
    (5, "Fire resistance", [
        "Columns and floor members of the mezzanine have a fire-resistance rating of {fire}, provided by an applied coating that the architect specifies.",
        "The mezzanine structure is protected to a fire-resistance rating of {fire}.",
    ]),
    (6, "Concrete cover", [
        "The clear cover is {cover_in} mm for beams and columns inside the building, {cover_dock} mm at the docks, and {cover_earth} mm for concrete placed against earth.",
    ]),
    (6, "Reinforcement of beams", [
        "Stirrups are spaced at not more than {stirrup_s} mm. In a beam narrower than {narrow} mm the main bars are not larger than {bar_max}.",
    ]),
    (6, "Slab on grade", [
        "The warehouse slab on grade is {slab_wh} mm thick and the office slab {slab_off} mm. Sawn joints are spaced at not more than {joint} m.",
        "Slabs on grade: {slab_wh} mm in the warehouse, {slab_off} mm in the offices, with sawn joints at {joint} m or less.",
    ]),
    (6, "Lap splices", [
        "Lap splices of main bars are {lap} bar diameters long and are staggered.",
    ]),
    (6, "Foundations", [
        "Footings are sized for an allowable bearing pressure of {bearing} kPa, to be confirmed by the geotechnical report before the foundation drawings are issued.",
        "The design bearing pressure under spread footings is {bearing} kPa, subject to the geotechnical engineer's confirmation.",
    ]),
    (7, "Openings in the mezzanine floor", [
        "An opening in the mezzanine floor larger than {opening} mm on any side is framed with beams on all sides.",
    ]),
    (7, "Guards at mezzanine edges", [
        "The open edge of the mezzanine has a guard {guard} mm high designed for {guard_load} kN per meter at its top, and a toe plate {toe} mm high.",
    ]),
    (7, "Stairs", [
        "Each stair to the mezzanine is at least {stair_w} mm wide. The mezzanine has not fewer than {stairs} stairs, and no point of its floor is farther than {travel} m from one of them.",
    ]),
]


def _use_table(values: dict, rng: random.Random) -> str:
    lines = ["The specified live load of a floor area is taken from this table for its use.", "",
             "| Use | Live load (kPa) |", "|---|---|"]
    for row, pool in zip(USE_ROWS, USE_POOLS):
        lines.append(f"| {row} | {rng.choice(pool)} |")
    return "\n".join(lines)


def _criteria_doc(index: int, rng: random.Random) -> list[dict]:
    project = _project(index, rng)
    values = {**_criteria_values(rng), **project}
    values["use_table"] = _use_table(values, rng)
    items, section, number = [], 0, 0
    for template_section, title, phrasings in CRITERIA:
        if title not in ("Purpose", "Deflection of storage mezzanine members", "Uses and live loads") \
                and rng.random() < 0.15:
            continue  # a clause left out, so that clause numbers differ from project to project
        if template_section != section:
            section, number = template_section, 0
        number += 1
        items.append({
            "id": f"{project['code']}-{section}.{number}",
            "title": f"{project['name']}, owner's design criteria, clause {section}.{number}: {title}",
            "text": rng.choice(phrasings).format(**values),
        })
    return items


# ------------------------------------------------ specification sections

SPECS = {
    "05 12 00 Structural Steel Framing": [
        ("Summary", "This section covers the supply, fabrication, and erection of the structural steel of the {name}, including the mezzanine framing and the stairs."),
        ("Shop drawings", "Shop drawings are submitted at least {a} working days before fabrication starts. The engineer returns them within {b} working days. Fabrication does not start on unreturned drawings."),
        ("Materials", "W shapes and hollow sections have a yield strength of {fy} MPa. Bolts are {bolt} mm in diameter unless the drawings show otherwise."),
        ("Welding inspection", "The inspection agency examines {c} percent of fillet welds visually and {d} percent of full-penetration welds by ultrasonic testing."),
        ("Erection tolerances", "Columns are plumb within 1 in {e}. The top of a mezzanine beam is within {f} mm of its specified level."),
        ("Primer", "The shop primer has a dry film thickness of at least {g} micrometers. Surfaces to receive fireproofing are left unprimed."),
        ("Galvanizing", "Galvanized members have a coating mass of at least {h} grams per square meter. Damaged areas are repaired with zinc-rich paint."),
        ("Grout", "Base plates are grouted with non-shrink grout within {i} days of the erection of the column, and before the floor above is loaded."),
        ("Anchor rods", "Anchor rods project {j} mm above the top of concrete and are set with a template. Rods out of position by more than {k} mm are reported to the engineer."),
        ("Camber", "Cambered beams are marked at midspan with the camber in millimeters. A measured camber within {l} mm of the specified value is accepted."),
    ],
    "03 30 00 Cast-in-Place Concrete": [
        ("Summary", "This section covers the concrete of the {name}: footings, slabs on grade, dock aprons, and elevated slabs."),
        ("Mix submittals", "Mix designs are submitted {a} working days before the first placement, with the strength history of each mix."),
        ("Slump and air", "The slump at the point of placement is {m} mm, within 20 mm. Exterior concrete has an air content of {n} percent."),
        ("Testing", "One set of {o} cylinders is taken for every {p} cubic meters placed, and not less than one set per day of placement."),
        ("Curing", "Slabs are cured wet for {q} days. Curing compound is not used on slabs that receive a bonded finish."),
        ("Formwork removal", "Soffit forms of elevated slabs stay in place until the concrete has reached {r} percent of its specified strength."),
        ("Joints", "Sawn joints in slabs on grade are cut within {s} hours of finishing, to a depth of one quarter of the slab thickness."),
        ("Cover", "The cover shown on the drawings is kept within {t} mm. Bar supports at exposed surfaces are plastic-tipped."),
        ("Cold weather", "Concrete placed when the air is below {u} degrees Celsius is protected and kept above 10 degrees Celsius for {q} days."),
    ],
    "05 31 00 Steel Deck": [
        ("Summary", "This section covers the steel deck of the mezzanine floor and of the roof of the {name}."),
        ("Deck profile", "The mezzanine deck is {v} mm deep with a steel thickness of at least {w} mm. Roof deck is 38 mm deep."),
        ("Fastening", "Deck is fastened to the supporting steel at every flute at the ends of a sheet and at {x} mm on center at intermediate supports."),
        ("Openings", "Openings cut in the deck on site that are larger than {y} mm are reported to the engineer before they are cut."),
        ("Deflection of the deck", "The deck supplier limits the deflection of the mezzanine deck under live load to span/{z} between beams."),
    ],
}


def _spec_values(rng: random.Random) -> dict:
    c = rng.choice
    return {
        "a": c([10, 15, 20]), "b": c([5, 7, 10]), "fy": c([300, 345, 350, 380]), "bolt": c([19, 22, 24]),
        "c": c([25, 50, 100]), "d": c([10, 25, 100]), "e": c([400, 500, 750]), "f": c([3, 5, 6]),
        "g": c([50, 65, 75]), "h": c([450, 600, 705]), "i": c([3, 7, 10]), "j": c([75, 90, 110]),
        "k": c([3, 5, 8]), "l": c([3, 5, 6]), "m": c([80, 100, 120]), "n": c([5, 6, 7]),
        "o": c([3, 4]), "p": c([50, 75, 100]), "q": c([3, 5, 7]), "r": c([70, 75, 80]),
        "s": c([8, 12, 18]), "t": c([5, 10, 12]), "u": c([0, 2, 5]), "v": c([38, 51, 76]),
        "w": c(["0.91", "1.21", "1.52"]), "x": c([300, 450, 600]), "y": c([150, 200, 300]),
        "z": c([180, 240, 300, 360]),
    }


def _spec_doc(index: int, rng: random.Random) -> list[dict]:
    project = _project(index, rng)
    section = rng.choice(list(SPECS))
    values = {**_spec_values(rng), **project}
    items = []
    for number, (title, text) in enumerate(SPECS[section], start=1):
        items.append({
            "id": f"{project['code']}-S{section[:2]}-{number}",
            "title": f"{project['name']}, specification section {section}, article {number}: {title}",
            "text": text.format(**values),
        })
    return items


# ---------------------------------------------------------- meeting notes

NOTES = [
    "{p1} ({r1}) asked whether the live load deflection limit of the storage mezzanine could be relaxed from span/{x1} to span/{x2}. {p2} ({r2}) will compare the two beam sizes and report at the next meeting. No change until then.",
    "{p1} ({r1}) confirmed rack post loads of {post} kN. {p2} ({r2}) will check the slab on grade for the new value and reissue the slab drawing if the thickness changes.",
    "The use of room {room} was discussed. The schedule calls it \"{roomname}\". {p1} ({r1}) could not say what will be stored there or how high. {p2} ({r2}) will ask the tenant; the live load stays open.",
    "{p1} ({r1}) reported that the shop drawings of the mezzanine framing are {days} working days late. The erection start moves to {day} {month}.",
    "The column guards at the forklift aisles were reviewed. The design load stays at {impact} kN applied {h} m above the floor. {p1} ({r1}) will send the guard supplier's detail.",
    "{p1} ({r1}) asked for a second pallet gate on the north edge of the mezzanine. {p2} ({r2}) will check the edge beam for the gate posts.",
    "Camber: {p1} ({r1}) noted that two girders arrived with a camber {mm} mm below the specified value. {p2} ({r2}) accepted them after a check of the floor level.",
    "The office floor vibration check was presented by {p1} ({r1}): the lowest frequency of the governing bay is {hz} Hz against the owner's limit. One beam was made deeper.",
    "{p1} ({r1}) raised the future extension to the east. Columns on the last grid line carry an allowance of {pct} percent on their axial load. No bracing will be placed in that wall.",
    "Concrete: the {day} {month} placement of the dock apron had a cylinder result of {mpa} MPa at 28 days. {p1} ({r1}) considers it acceptable; {p2} ({r2}) will file the report.",
    "{p1} ({r1}) will issue the list of design live loads by room before {day} {month}, so that the floor load signs can be ordered.",
    "The fire-resistance rating of the mezzanine columns was confirmed as {fire} by {p1} ({r1}). The coating thickness is by the architect.",
    "The geotechnical report gives an allowable bearing pressure of {bearing} kPa. {p1} ({r1}) will resize the footings on grid line {grid}.",
    "{p1} ({r1}) asked that every calculation note quote the clause numbers of the owner's criteria. {p2} ({r2}) agreed and will add them to the notes already issued.",
    "A deviation request for higher-strength steel in the transfer girder was discussed. {p1} ({r1}) will submit it on the owner's form; an answer is expected within {days} working days.",
    "Roof: the deflection of the purlins that carry the sprinkler main was checked against span/{x1}. {p1} ({r1}) confirmed that the limit is met.",
]
ROOM_NAMES = ["general storage", "flex space", "archive", "multi-purpose room", "staging", "tenant area",
              "stock room", "returns hold"]


def _notes_doc(index: int, rng: random.Random) -> list[dict]:
    project = _project(index, rng)
    c = rng.choice
    meeting = rng.randint(2, 40)
    date = f"{rng.randint(1, 28)} {c(MONTHS)} {c([2024, 2025, 2026])}"
    items = []
    for number, template in enumerate(rng.sample(NOTES, rng.randint(6, 10)), start=1):
        r1, r2 = rng.sample(ROLES, 2)
        x1, x2 = rng.sample([300, 360, 400, 480, 500, 600], 2)  # never the guide's 450
        text = template.format(
            p1=_person(rng), p2=_person(rng), r1=r1, r2=r2, x1=x1, x2=x2,
            post=c([48, 55, 70, 85]), room=rng.randint(101, 340), roomname=c(ROOM_NAMES),
            days=c([4, 6, 8, 15]), day=rng.randint(1, 28), month=c(MONTHS),
            impact=c([30, 36, 50, 60]), h=c(["0.6", "0.75", "1.0", "1.2"]), mm=c([4, 6, 9]),
            hz=c(["4.6", "5.1", "6.2", "7.4"]), pct=c([10, 20, 25]), mpa=c([33, 36, 38, 41]),
            fire=c(["1 hour", "1.5 hours", "2 hours"]), bearing=c([150, 200, 250, 300]),
            grid=c("ABCDEFGH"),
        )
        items.append({
            "id": f"{project['code']}-M{meeting:02d}-{number}",
            "title": f"{project['name']}, design coordination meeting {meeting}, {date}, item {number}",
            "text": text,
        })
    return items


# ------------------------------------------------------------ the collection

def _words(text: str) -> int:
    return len(text.split())


def guide_pages() -> float:
    """The length of the Mini Design Guide in pages of 500 words."""
    return _words(GUIDE_FILE.read_text(encoding="utf-8")) / WORDS_PER_PAGE


def count_pages(items: list[dict]) -> float:
    """Pages of 500 words in a list of {'id', 'title', 'text'}; titles are counted."""
    return sum(_words(item["title"]) + _words(item["text"]) for item in items) / WORDS_PER_PAGE


def _document(index: int) -> list[dict]:
    """Filler document number `index`. Its content depends on the index alone."""
    rng = random.Random(SEED * 100003 + index)
    # the first document is another project's criteria: the nearest miss comes first
    kind = index % 5
    if kind in (0, 3):
        return _criteria_doc(index, rng)
    if kind in (1, 4):
        return _notes_doc(index, rng)
    return _spec_doc(index, rng)


def build_corpus(pages: int, guide_pages_: float | None = None) -> list[dict]:
    """Filler that brings guide + filler to about `pages` pages (500 words each).

    Whole documents are added until the total reaches the target, so the
    result may exceed it by part of one document. The same call always returns
    the same list, and build_corpus(100) starts with build_corpus(10).
    Returns a list of {'id', 'title', 'text'}, one item per clause, article, or
    meeting item.
    """
    start = guide_pages() if guide_pages_ is None else guide_pages_
    items: list[dict] = []
    total, index = start, 0
    while total < pages:
        document = _document(index)
        items.extend(document)
        total += count_pages(document)
        index += 1
    return items
