import math
import random
import time
from dataclasses import dataclass, field
from typing import List, Dict, Set, Tuple


@dataclass
class EnvObject:
    id: str
    kind: str  # "heater" | "door" | "window"
    x: float
    y: float
    power: float


@dataclass
class Table:
    id: int
    x: float
    y: float
    capacity: int = 10
    wheelchair_accessible: bool = False
    warmth_score: float = 50.0
    guest_ids: List[str] = field(default_factory=list)


@dataclass
class Guest:
    id: str
    name: str
    family_id: str
    age_group: str  # "elderly" | "adult" | "kid"
    needs_wheelchair: bool = False
    cannot_sit_with: Set[str] = field(default_factory=set)
    is_locked: bool = False
    table_id: int = -1


def compute_heatmap(tables: List[Table], env_objects: List[EnvObject]) -> Dict[int, float]:
    raw_scores = {}
    for t in tables:
        score = 50.0
        for obj in env_objects:
            dist_sq = (t.x - obj.x) ** 2 + (t.y - obj.y) ** 2
            dist_sq = max(dist_sq, 4.0)
            if obj.kind == "heater":
                score += (obj.power * 25.0) / dist_sq
            elif obj.kind in ("door", "window"):
                score -= (obj.power * 25.0) / dist_sq
        raw_scores[t.id] = score

    min_s = min(raw_scores.values())
    max_s = max(raw_scores.values())
    span = max(max_s - min_s, 1e-5)

    for t in tables:
        norm = ((raw_scores[t.id] - min_s) / span) * 100.0
        t.warmth_score = round(norm, 1)

    return {t.id: t.warmth_score for t in tables}


def calculate_table_penalty(table: Table, guests: Dict[str, Guest]) -> float:
    penalty = 0.0
    occupants = [guests[gid] for gid in table.guest_ids]

    if len(occupants) > table.capacity:
        penalty += 50000 * (len(occupants) - table.capacity)

    wc_count = sum(1 for g in occupants if g.needs_wheelchair)
    if wc_count > 0 and not table.wheelchair_accessible:
        penalty += 20000 * wc_count

    occ_set = set(table.guest_ids)
    for g in occupants:
        conflicts = g.cannot_sit_with.intersection(occ_set)
        if conflicts:
            penalty += 15000 * len(conflicts)

    for g in occupants:
        if g.age_group == "elderly":
            if table.warmth_score < 35:
                penalty += 10000 + (35 - table.warmth_score) * 100
            else:
                penalty -= table.warmth_score * 0.5

    family_counts: Dict[str, int] = {}
    for g in occupants:
        family_counts[g.family_id] = family_counts.get(g.family_id, 0) + 1
    for fam, count in family_counts.items():
        if count == 1:
            penalty += 40
        else:
            penalty -= count * 10

    return penalty


def total_penalty(tables: List[Table], guests: Dict[str, Guest]) -> float:
    return sum(calculate_table_penalty(t, guests) for t in tables)


def smart_greedy_place(tables: List[Table], guests: Dict[str, Guest], guest_ids_to_place: List[str]):
    def priority(gid: str):
        g = guests[gid]
        if g.needs_wheelchair:
            return (0, g.family_id)
        if g.age_group == "elderly":
            return (1, g.family_id)
        if g.cannot_sit_with:
            return (2, g.family_id)
        return (3, g.family_id)

    sorted_ids = sorted(guest_ids_to_place, key=priority)
    for gid in sorted_ids:
        g = guests[gid]
        best_table = None
        best_score = float("inf")
        for t in tables:
            if len(t.guest_ids) >= t.capacity:
                continue
            t.guest_ids.append(gid)
            g.table_id = t.id
            p = calculate_table_penalty(t, guests)
            t.guest_ids.pop()
            if p < best_score:
                best_score = p
                best_table = t
        if best_table:
            best_table.guest_ids.append(gid)
            g.table_id = best_table.id


def simulated_annealing(
    tables: List[Table],
    guests: Dict[str, Guest],
    mutable_table_ids: Set[int],
    iterations: int = 8000,
    start_temp: float = 200.0,
    cooling_rate: float = 0.9992,
):
    table_map = {t.id: t for t in tables}
    mutable_tables = [table_map[tid] for tid in mutable_table_ids]
    temp = start_temp

    for _ in range(iterations):
        if len(mutable_tables) < 2:
            break
        t1, t2 = random.sample(mutable_tables, 2)
        if not t1.guest_ids or not t2.guest_ids:
            continue

        cand1 = [gid for gid in t1.guest_ids if not guests[gid].is_locked]
        cand2 = [gid for gid in t2.guest_ids if not guests[gid].is_locked]
        if not cand1 or not cand2:
            continue

        g1 = random.choice(cand1)
        g2 = random.choice(cand2)

        old_cost = calculate_table_penalty(t1, guests) + calculate_table_penalty(t2, guests)

        t1.guest_ids.remove(g1)
        t2.guest_ids.remove(g2)
        t1.guest_ids.append(g2)
        t2.guest_ids.append(g1)
        new_cost = calculate_table_penalty(t1, guests) + calculate_table_penalty(t2, guests)

        delta = new_cost - old_cost
        if delta < 0 or random.random() < math.exp(-delta / max(temp, 1e-5)):
            guests[g1].table_id = t2.id
            guests[g2].table_id = t1.id
        else:
            t1.guest_ids.remove(g2)
            t2.guest_ids.remove(g1)
            t1.guest_ids.append(g1)
            t2.guest_ids.append(g2)

        temp *= cooling_rate


def repair_affected_partition(
    tables: List[Table],
    guests: Dict[str, Guest],
    old_heatmap: Dict[int, float],
    new_heatmap: Dict[int, float],
    new_guest_ids: List[str] = None,
    warmth_shift_threshold: float = 12.0,
) -> Tuple[Set[int], int]:
    new_guest_ids = new_guest_ids or []
    dirty_tables: Set[int] = set()

    for t in tables:
        if abs(new_heatmap[t.id] - old_heatmap[t.id]) >= warmth_shift_threshold:
            dirty_tables.add(t.id)
        if len(t.guest_ids) < t.capacity and new_guest_ids:
            dirty_tables.add(t.id)

    if dirty_tables:
        base_tables = [t for t in tables if t.id in dirty_tables]
        for bt in base_tables:
            neighbors = sorted(
                tables,
                key=lambda x: (x.x - bt.x) ** 2 + (x.y - bt.y) ** 2
            )[:3]
            for n in neighbors:
                dirty_tables.add(n.id)

    if new_guest_ids:
        target_tables = [t for t in tables if t.id in dirty_tables]
        smart_greedy_place(target_tables, guests, new_guest_ids)

    simulated_annealing(tables, guests, dirty_tables, iterations=3000, start_temp=120.0)
    return dirty_tables, len(dirty_tables)


def generate_mock_wedding():
    random.seed(42)
    tables = []
    tid = 0
    for row in range(6):
        for col in range(7):
            is_wc = (col == 0 or col == 6)
            tables.append(Table(id=tid, x=col * 4.0, y=row * 4.0, capacity=10, wheelchair_accessible=is_wc))
            tid += 1

    env_objects = [
        EnvObject(id="h1", kind="heater", x=12.0, y=4.0, power=8.0),
        EnvObject(id="h2", kind="heater", x=12.0, y=16.0, power=8.0),
        EnvObject(id="d1", kind="door", x=0.0, y=10.0, power=9.0),
        EnvObject(id="w1", kind="window", x=24.0, y=0.0, power=5.0),
    ]

    guests: Dict[str, Guest] = {}
    guest_counter = 0
    for fam_idx in range(80):
        fam_id = f"FAM_{fam_idx:02d}"
        for member_idx in range(5):
            gid = f"G_{guest_counter:03d}"
            age = "elderly" if member_idx == 0 and fam_idx < 45 else ("kid" if member_idx == 4 else "adult")
            wc = (member_idx == 0 and fam_idx < 12)
            guests[gid] = Guest(
                id=gid,
                name=f"Guest_{guest_counter}",
                family_id=fam_id,
                age_group=age,
                needs_wheelchair=wc,
            )
            guest_counter += 1

    rival_pairs = [("G_001", "G_051"), ("G_101", "G_151"), ("G_201", "G_251")]
    for a, b in rival_pairs:
        guests[a].cannot_sit_with.add(b)
        guests[b].cannot_sit_with.add(a)

    return tables, env_objects, guests


if __name__ == "__main__":
    tables, env_objects, guests = generate_mock_wedding()
    t0 = time.time()
    old_heatmap = compute_heatmap(tables, env_objects)
    smart_greedy_place(tables, guests, list(guests.keys()))
    before_sa = total_penalty(tables, guests)
    simulated_annealing(tables, guests, {t.id for t in tables}, iterations=12000)
    after_sa = total_penalty(tables, guests)
    print(f"Solved 400 guests in {(time.time() - t0)*1000:.0f} ms | Penalty: {before_sa:.1f} -> {after_sa:.1f}")

    env_objects[0].x = 20.0
    env_objects[0].y = 18.0
    new_ids = []
    for i in range(6):
        gid = f"RSVP_NEW_{i}"
        guests[gid] = Guest(id=gid, name=f"LateGuest_{i}", family_id="FAM_LATE", age_group="elderly" if i == 0 else "adult")
        new_ids.append(gid)

    t1 = time.time()
    new_heatmap = compute_heatmap(tables, env_objects)
    dirty, count = repair_affected_partition(tables, guests, old_heatmap, new_heatmap, new_guest_ids=new_ids)
    print(f"Repaired in {(time.time() - t1)*1000:.0f} ms | Touched {count}/{len(tables)} tables: {sorted(list(dirty))}")
