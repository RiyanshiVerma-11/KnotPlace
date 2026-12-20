from dataclasses import asdict
from typing import List, Dict, Any
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from mangum import Mangum
import traceback

from solver import (
    EnvObject, Table, Guest,
    compute_heatmap, smart_greedy_place,
    simulated_annealing, repair_affected_partition,
    total_penalty, generate_mock_wedding
)
from scanner import scan_room_photo

app = FastAPI(title="Shaadi Seating Solver API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class SolveRequest(BaseModel):
    tables: List[Dict[str, Any]]
    env_objects: List[Dict[str, Any]]
    guests: List[Dict[str, Any]]


class RepairRequest(BaseModel):
    tables: List[Dict[str, Any]]
    env_objects: List[Dict[str, Any]]
    guests: List[Dict[str, Any]]
    old_heatmap: Dict[str, float]
    new_guest_ids: List[str] = []


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/mock-data")
def get_mock_data():
    tables, env_objects, guests = generate_mock_wedding()
    return {
        "tables": [asdict(t) for t in tables],
        "env_objects": [asdict(e) for e in env_objects],
        "guests": [{**asdict(g), "cannot_sit_with": list(g.cannot_sit_with)} for g in guests.values()],
    }


@app.post("/scan-room")
async def scan_room(
    file: UploadFile = File(...),
    room_width_m: float = Form(28.0),
    room_depth_m: float = Form(24.0),
):
    try:
        image_bytes = await file.read()
        content_type = file.content_type or "image/png"
        return scan_room_photo(image_bytes, room_width_m, room_depth_m, content_type=content_type)
    except Exception as e:
        return {"error": str(e), "trace": traceback.format_exc()}


@app.post("/generate")
def generate_seating(req: SolveRequest):
    tables = [Table(**t) for t in req.tables]
    envs = [EnvObject(**e) for e in req.env_objects]
    guests = {
        g["id"]: Guest(**{**g, "cannot_sit_with": set(g.get("cannot_sit_with", []))})
        for g in req.guests
    }

    for t in tables:
        t.guest_ids = []

    heatmap = compute_heatmap(tables, envs)
    smart_greedy_place(tables, guests, list(guests.keys()))
    simulated_annealing(tables, guests, {t.id for t in tables}, iterations=12000)

    return {
        "heatmap": heatmap,
        "penalty": round(total_penalty(tables, guests), 1),
        "tables": [asdict(t) for t in tables],
        "guests": [{**asdict(g), "cannot_sit_with": list(g.cannot_sit_with)} for g in guests.values()],
    }


@app.post("/repair")
def repair_seating(req: RepairRequest):
    tables = [Table(**t) for t in req.tables]
    envs = [EnvObject(**e) for e in req.env_objects]
    guests = {
        g["id"]: Guest(**{**g, "cannot_sit_with": set(g.get("cannot_sit_with", []))})
        for g in req.guests
    }
    old_hm = {int(k): v for k, v in req.old_heatmap.items()}

    new_heatmap = compute_heatmap(tables, envs)
    dirty_ids, touched_count = repair_affected_partition(
        tables, guests, old_hm, new_heatmap, new_guest_ids=req.new_guest_ids
    )

    return {
        "heatmap": new_heatmap,
        "dirty_tables": sorted(list(dirty_ids)),
        "touched_count": touched_count,
        "penalty": round(total_penalty(tables, guests), 1),
        "tables": [asdict(t) for t in tables],
        "guests": [{**asdict(g), "cannot_sit_with": list(g.cannot_sit_with)} for g in guests.values()],
    }


handler = Mangum(app)
