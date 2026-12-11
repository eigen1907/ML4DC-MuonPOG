"""Collect annual metadata and official certification snapshots."""

import argparse
import csv
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import sys
from urllib.parse import parse_qsl, urlsplit

import requests

from src.config import (DCS_DATA, GOLDEN_JSON_DATA, MUON_JSON_DATA, OMS_DATA, OMS_LS_DATA,
                        OMS_RUNS_DATA, RR_DATA, SPECIAL_JSON_DATA, cached_runs)

ACTIVE_RR_COMPONENTS = (
    "muon-muon", "tracker-track", "tracker-pixel", "tracker-strip",
    "csc-csc", "dt-dt", "rpc-rpc", "gem-gem",
    "l1t-l1t", "l1t-l1tmu", "hlt-hlt", "hlt-muons",
    "ecal-ecal", "hcal-hcal", "egamma-egamma", "jetmet-jetmet", "lumi-lumi",
)
OMS_LS_CSV_COLUMNS = ("run_number", "ls", "delivered_lumi", "recorded_lumi", "pileup")

METADATA_DIRS = {
    "dcs": DCS_DATA,
    "muon_json": MUON_JSON_DATA,
    "golden_json": GOLDEN_JSON_DATA,
    "special_json": SPECIAL_JSON_DATA,
    "oms": OMS_DATA,
    "rr": RR_DATA,
}
OMS = "https://cmsoms.cern.ch/agg/api/v1/"
RR = "https://cmsrunregistry.web.cern.ch/api"
OMS_FIELDS = (
    "run_number", "lumisection_number", "start_time",
    "delivered_lumi_per_lumisection", "recorded_lumi_per_lumisection", "pileup",
)


def setup_tls():
    if sys.platform == "darwin":
        import truststore
        truststore.inject_into_ssl()


def json_response(response):
    response.raise_for_status()
    if "json" not in response.headers.get("content-type", "").lower():
        raise ValueError("Expected JSON; check CERN authentication")
    return json.loads(response.content)


def metadata_path(source, year):
    return METADATA_DIRS[source]/f"{year}.json"


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def dcs_url(year):
    base = "https://cms-service-dqmdc.web.cern.ch/CAF/certification/"
    if year == 2023:
        return base + "Collisions23/DCSOnly_JSONS/Collisions23_13p6TeV_eraBCD_366403_370790_DCSOnly_TkPx.json"
    if year not in (2024, 2025, 2026):
        raise ValueError("Supported DCS snapshots: 2023–2026")
    short = str(year)[2:]
    return base + f"Collisions{short}/DCSOnly_JSONS/dailyDCSOnlyJSON/Collisions{short}_13p6TeV_Latest.json"


def dcs_collect(years, *, session=None):
    """Public tracker-ready intervals; preserve downloaded JSON bytes."""
    session = session or requests.Session()
    for year in years:
        path = metadata_path("dcs", year)
        response = session.get(dcs_url(year), timeout=60)
        payload = json_response(response)
        if not isinstance(payload, dict) or not payload:
            raise ValueError("Expected nonempty DCS run/LS intervals")
        for run, ranges in payload.items():
            if not str(run).isdigit() or int(run) <= 0 or not isinstance(ranges, list):
                raise ValueError("Invalid DCS run")
            for pair in ranges:
                if (not isinstance(pair, list) or len(pair) != 2
                        or any(type(x) is not int for x in pair) or not 0 < pair[0] <= pair[1]):
                    raise ValueError("Invalid inclusive DCS LS range")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(response.content)



def validate_lumi_mask(payload):
    """Validate the standard inclusive CMS run-to-LS-interval JSON format."""
    if not isinstance(payload, dict) or not payload:
        raise ValueError('Expected a nonempty CMS run/LS certification JSON')
    for run, ranges in payload.items():
        if not str(run).isdigit() or int(run) <= 0 or not isinstance(ranges, list):
            raise ValueError('Invalid certification run')
        for pair in ranges:
            if (not isinstance(pair, list) or len(pair) != 2
                    or any(type(x) is not int for x in pair) or not 0 < pair[0] <= pair[1]):
                raise ValueError('Invalid inclusive certification LS range')


def muon_collect(years, *, session=None):
    """Save official annual nominal-pp Muon masks verbatim.

    Exact case-insensitive filename matching excludes per-era, pp-reference,
    low-PU, and before-review alternatives. Choose the largest ending run,
    not the directory's incidental ordering.
    """
    session = session or requests.Session()
    provenance_path = MUON_JSON_DATA/'sources.json'
    provenance = json.loads(provenance_path.read_text()) if provenance_path.is_file() else {}
    for year in years:
        if year not in (2024, 2025, 2026):
            raise ValueError('Supported Muon certification years: 2024–2026')
        base = f'https://cms-service-dqmdc.web.cern.ch/CAF/certification/Collisions{str(year)[-2:]}/'
        listing = session.get(base, timeout=60)
        listing.raise_for_status()
        names = {link.rsplit('/', 1)[-1] for link in
                 re.findall(r'href=[\"\']([^\"\']+)[\"\']', listing.text, re.IGNORECASE)}
        pattern = re.compile(rf'Cert_Collisions{year}_(\d+)_(\d+)_muon\.json', re.IGNORECASE)
        candidates = [(int(match[2]), int(match[1]), name) for name in names
                      if (match := pattern.fullmatch(name))]
        if not candidates:
            raise ValueError(f'No official Muon certification JSON found for {year}')
        name = max(candidates)[2]
        path = MUON_JSON_DATA/f'{year}.json'
        response = session.get(base + name, timeout=60)
        payload = json_response(response)
        validate_lumi_mask(payload)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(response.content)
        digest = hashlib.sha256(response.content).hexdigest()
        provenance[path.name] = dict(url=base+name, sha256=digest)
        write_json(provenance_path, provenance)
        print(f'{path}: {base + name}\n  sha256 {digest}')


def special_collect(years, *, session=None):
    """Save official CAF special-operation JSONs (lowPU, lowE, RefToRef_PU7) into metadata/json/special/."""
    session = session or requests.Session()
    provenance_path = SPECIAL_JSON_DATA/'sources.json'
    provenance = json.loads(provenance_path.read_text()) if provenance_path.is_file() else {}
    for year in years:
        if year not in (2024, 2025, 2026):
            raise ValueError('Supported special certification years: 2024–2026')
        base = f'https://cms-service-dqmdc.web.cern.ch/CAF/certification/Collisions{str(year)[-2:]}/'
        listing = session.get(base, timeout=60)
        listing.raise_for_status()
        names = {link.rsplit('/', 1)[-1] for link in
                 re.findall(r'href=[\"\']([^\"\']+)[\"\']', listing.text, re.IGNORECASE)}
        targets = []
        if year == 2024:
            low_pu = next((n for n in names if n.lower() == 'lowpu.json'), None)
            if low_pu is None:
                raise ValueError('No official 2024 low-PU certification JSON found')
            targets.append((low_pu, SPECIAL_JSON_DATA/'2024_lowPU.json'))
        elif year == 2025:
            low_pu = next((n for preferred in ('2025_lowpu_updated.json', '2025_lowpu.json')
                           for n in names if n.lower() == preferred), None)
            if low_pu is None:
                raise ValueError('No official 2025 low-PU certification JSON found')
            targets.append((low_pu, SPECIAL_JSON_DATA/'2025_lowPU.json'))
        elif year == 2026:
            low_pu = [n for n in names if n.lower() == f'cert_collisions{year}_lowpu.json']
            if len(low_pu) != 1:
                raise ValueError('Expected one official 2026 low-PU certification JSON')
            targets.append((low_pu[0], SPECIAL_JSON_DATA/'2026_lowPU.json'))
        for pattern, out_name in (
            (rf'Cert_Collisions{year}_RefToRef_PU7.*\.json', f'{year}_refToRef_PU7.json'),
            (rf'Cert_Collisions{year}_lowE\.json', f'{year}_lowE.json'),
        ):
            matches = sorted(n for n in names if re.fullmatch(pattern, n, re.IGNORECASE))
            if matches:
                targets.append((matches[-1], SPECIAL_JSON_DATA/out_name))
        for name, path in targets:
            response = session.get(base + name, timeout=60)
            if (year == 2025 and name.lower() == '2025_lowpu_updated.json'
                    and response.status_code == 404):
                fallback = next((item for item in names if item.lower() == '2025_lowpu.json'), None)
                if fallback is not None:
                    name = fallback
                    response = session.get(base + name, timeout=60)
            payload = json_response(response)
            validate_lumi_mask(payload)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(response.content)
            digest = hashlib.sha256(response.content).hexdigest()
            provenance[path.name] = dict(url=base+name, sha256=digest)
            write_json(provenance_path, provenance)
            print(f'{path}: {base + name}\n  sha256 {digest}')


def golden_collect(years, *, session=None):
    """Save the latest official annual Golden JSON verbatim, without alternatives."""
    session = session or requests.Session()
    provenance_path = GOLDEN_JSON_DATA/'sources.json'
    provenance = json.loads(provenance_path.read_text()) if provenance_path.is_file() else {}
    for year in years:
        if year not in (2024, 2025, 2026):
            raise ValueError('Supported Golden certification years: 2024–2026')
        base = f'https://cms-service-dqmdc.web.cern.ch/CAF/certification/Collisions{str(year)[-2:]}/'
        listing = session.get(base, timeout=60)
        listing.raise_for_status()
        names = {link.rsplit('/', 1)[-1] for link in
                 re.findall(r'href=[\"\']([^\"\']+)[\"\']', listing.text, re.IGNORECASE)}
        pattern = re.compile(rf'Cert_Collisions{year}_(\d+)_(\d+)_golden\.json', re.IGNORECASE)
        candidates = [(int(match[2]), int(match[1]), name) for name in names
                      if (match := pattern.fullmatch(name))]
        if not candidates:
            raise ValueError(f'No official Golden certification JSON found for {year}')
        name = max(candidates)[2]
        response = session.get(base+name, timeout=60)
        validate_lumi_mask(json_response(response))
        path = metadata_path('golden_json', year)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(response.content)
        digest = hashlib.sha256(response.content).hexdigest()
        provenance[path.name] = dict(url=base+name, sha256=digest)
        write_json(provenance_path, provenance)
        print(f'{path}: {base+name}\n  sha256 {digest}')


def oms_pages(session, endpoint, query):
    """Read all pages, retaining only requested LS attributes."""
    params, selected, seen = {"page[limit]": 1000, **query}, [], set()
    while True:
        key = tuple(sorted((name, str(value)) for name, value in params.items()))
        if key in seen:
            raise ValueError("OMS pagination did not advance")
        seen.add(key)
        payload = json_response(session.get(OMS+endpoint, params=params, timeout=60))
        rows = payload.get("data")
        if not isinstance(rows, list):
            raise ValueError("Expected an OMS data array")
        selected.extend({name: row["attributes"].get(name) for name in OMS_FIELDS} for row in rows)
        link = payload.get("links", {}).get("next")
        link = link.get("href") if isinstance(link, dict) else link
        if not link:
            total = payload.get("meta", {}).get("totalResourceCount")
            if total is not None and len(selected) != int(total):
                raise ValueError("Incomplete OMS pagination")
            return selected
        pagination = {name: value for name, value in parse_qsl(urlsplit(link).query)
                      if name.startswith("page[")}
        if not rows or endpoint != "lumisections" or not pagination:
            raise ValueError("Invalid OMS pagination")
        params = {**query, **pagination}


def write_csv(path, fieldnames, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    temporary.replace(path)


def _read_oms_ls_csv(path):
    if not path.is_file():
        return []
    rows = []
    with path.open("r", newline="") as handle:
        for row in csv.DictReader(handle):
            rows.append({
                "run_number": int(row["run_number"]),
                "ls": int(row["ls"]),
                "delivered_lumi": row["delivered_lumi"],
                "recorded_lumi": row["recorded_lumi"],
                "pileup": row["pileup"],
            })
    return rows


def validate_oms(rows):
    identifiers = [(row.get("run_number"), row.get("ls", row.get("lumisection_number"))) for row in rows]
    if (any(type(value) is not int or value <= 0 for pair in identifiers for value in pair)
            or len(set(identifiers)) != len(identifiers)):
        raise ValueError("Invalid or duplicate OMS run/LS identifiers")


def _to_oms_ls_row(row):
    return {
        "run_number": int(row["run_number"]),
        "ls": int(row["lumisection_number"]),
        "delivered_lumi": "" if row.get("delivered_lumi_per_lumisection") is None else row["delivered_lumi_per_lumisection"],
        "recorded_lumi": "" if row.get("recorded_lumi_per_lumisection") is None else row["recorded_lumi_per_lumisection"],
        "pileup": "" if row.get("pileup") is None else row["pileup"],
    }


def oms_collect_run(run, session, years=None, cache=None):
    """Update one run; an optional batch cache defers annual CSV writes."""
    rows = oms_pages(session, "lumisections", {
        "filter[run_number][EQ]": run, "fields": ",".join(OMS_FIELDS)})
    if not rows or any(row.get("run_number") != run for row in rows):
        raise ValueError("OMS run unavailable or returned another run")
    try:
        observed_years = {datetime.fromisoformat(row["start_time"].replace("Z", "+00:00")).year for row in rows}
    except (KeyError, TypeError, ValueError, AttributeError) as error:
        raise ValueError("OMS LS timestamps are needed to select the annual file") from error
    if len(observed_years) != 1:
        raise ValueError("OMS run spans multiple years; no annual file was changed")
    year = observed_years.pop()
    if years and year not in years:
        raise ValueError("OMS run does not belong to the requested year")
    compact = [_to_oms_ls_row(row) for row in rows]
    validate_oms(compact)
    path = OMS_LS_DATA / f"{year}.csv"
    previous = cache.get(year) if cache is not None else None
    if previous is None:
        previous = _read_oms_ls_csv(path)
    merged = [row for row in previous if row.get("run_number") != run] + compact
    if cache is not None:
        cache[year] = merged
        return merged
    validate_oms(merged)
    merged.sort(key=lambda row: (row["run_number"], row["ls"]))
    write_csv(path, OMS_LS_CSV_COLUMNS, merged)
    return merged


def oms_collect_runs(runs, session, years=None, auth=None):
    """Collect a batch in memory and save each annual OMS LS CSV once."""
    cache, saved, failed = {}, 0, 0
    for run in runs:
        try:
            if auth is not None:
                session.headers.update(auth.authparams()["headers"])
            oms_collect_run(run, session, years, cache)
            saved += 1
        except (requests.RequestException, ValueError, OSError, KeyError) as error:
            failed += 1
            print(f"OMS run {run} skipped: {error}", file=sys.stderr)
    for year, rows in cache.items():
        validate_oms(rows)
        rows.sort(key=lambda row: (row["run_number"], row["ls"]))
        write_csv(OMS_LS_DATA / f"{year}.csv", OMS_LS_CSV_COLUMNS, rows)
    return saved, failed


def oms_collect_run_metadata(runs, session, years=None, auth=None):
    """Fetch run-level OMS attributes into metadata/oms/runs/{year}.csv."""
    runs = sorted(set(int(r) for r in runs))
    if not runs:
        raise ValueError("Expected one or more positive run numbers")
    collected, failed = {}, 0
    batch_size = 50
    for start in range(0, len(runs), batch_size):
        batch = runs[start:start + batch_size]
        if auth is not None:
            session.headers.update(auth.authparams()["headers"])
        params = {
            "filter[run_number][IN]": ",".join(str(r) for r in batch),
            "page[limit]": max(100, batch_size * 2),
        }
        try:
            payload = json_response(session.get(OMS + "runs", params=params, timeout=60))
            rows = payload.get("data")
            if not isinstance(rows, list):
                raise ValueError("Expected an OMS runs data array")
        except (requests.RequestException, ValueError, OSError, KeyError) as error:
            print(f"OMS runs batch {batch[0]}–{batch[-1]} failed ({error}); retrying individually", file=sys.stderr)
            rows = []
            for run in batch:
                try:
                    if auth is not None:
                        session.headers.update(auth.authparams()["headers"])
                    one = json_response(session.get(OMS + "runs", params={
                        "filter[run_number][EQ]": run, "page[limit]": 10}, timeout=60))
                    rows.extend(one.get("data") or [])
                except (requests.RequestException, ValueError, OSError, KeyError) as err:
                    failed += 1
                    print(f"OMS run metadata {run} skipped: {err}", file=sys.stderr)
        for item in rows:
            attrs = dict(item.get("attributes") or {})
            run = attrs.get("run_number")
            if type(run) is not int or run <= 0:
                continue
            ts = attrs.get("start_time") or attrs.get("end_time")
            if not ts:
                failed += 1
                continue
            year = datetime.fromisoformat(str(ts).replace("Z", "+00:00")).year
            if years and year not in years:
                continue
            flat = {k: (";".join(str(x) for x in v) if isinstance(v, list) else ("" if v is None else v))
                    for k, v in attrs.items()}
            collected.setdefault(year, {})[run] = flat
        if (start // batch_size + 1) % 5 == 0 or start + batch_size >= len(runs):
            total_got = sum(len(v) for v in collected.values())
            print(f"OMS runs: {total_got}/{len(runs)} collected", flush=True)
    saved = 0
    for year, by_run in sorted(collected.items()):
        path = OMS_RUNS_DATA / f"{year}.csv"
        existing = {}
        if path.is_file():
            with path.open("r", newline="") as handle:
                for row in csv.DictReader(handle):
                    if row.get("run_number"):
                        existing[int(row["run_number"])] = row
        existing.update(by_run)
        ordered = [existing[r] for r in sorted(existing)]
        all_keys = list(dict.fromkeys(["run_number"] + [k for rec in ordered for k in rec]))
        write_csv(path, all_keys, ordered)
        saved += len(by_run)
        print(f"{path}: {len(ordered)} runs saved", flush=True)
    return saved, failed


def rr_session():
    cache = Path(os.environ.setdefault("TSGAUTH_AUTHDIR", str(Path.home()/".cache/ml4dc-rr-auth")))
    cache.mkdir(parents=True, exist_ok=True, mode=0o700)
    from tsgauth.oidcauth import KerbSessionAuth
    session = KerbSessionAuth(url=RR+"/runs", use_auth_file=True).session()
    if urlsplit(session.get(RR+"/runs", timeout=30).url).hostname != urlsplit(RR).hostname:
        raise ValueError("Run Registry SSO did not reach the application")
    return session


def rr_datasets(session, name, runs=None):
    """List RR dataset records; LS states are fetched after source selection."""
    if runs is not None:
        runs = list(runs)
        if not runs:
            return []
    records, seen, expected, page = [], set(), None, 0
    filters = {"name": name}
    if runs is not None:
        filters["run_number"] = list(runs)
    while True:
        query = dict(page=page, filter=filters, page_size=100, sortings=[])
        payload = json_response(session.post(RR+"/datasets_filtered_ordered", json=query,
                                             timeout=30, allow_redirects=False))
        rows, count = payload["datasets"], int(payload["count"])
        if not isinstance(rows, list) or count < 0 or (expected is not None and count != expected):
            raise ValueError("Invalid RR dataset catalogue")
        expected = count
        for row in rows:
            run = row["run_number"]
            if (row["name"] != name or type(run) is not int or run <= 0 or run in seen
                    or (runs is not None and run not in runs)):
                raise ValueError("Duplicate or unexpected RR dataset")
            seen.add(run)
            records.append({"run_number": run, "rr_dataset": name, "deleted": bool(row.get("deleted"))})
        if len(seen) == expected:
            return records
        if len(seen) > expected or not rows:
            raise ValueError("Incomplete RR pagination")
        page += 1


def rr_component_ranges(ranges):
    """Keep every RR triplet, merging adjacent equal values per component.

    The joint endpoint supplies actual LS numbers, including missing-LS ranges.
    Reorganizing it avoids repeating all components at each component's change.
    """
    if not isinstance(ranges, list):
        raise ValueError("Expected RR lumisection ranges")
    components, last_end = {}, 0
    for row in ranges:
        first, last = row.get("start"), row.get("end")
        if (type(first) is not int or type(last) is not int
                or first != last_end + 1 or last < first):
            raise ValueError("Expected contiguous inclusive RR LS ranges starting at 1")
        values = {key: value for key, value in row.items() if key not in ("start", "end")}
        if not values or (components and values.keys() != components.keys()):
            raise ValueError("RR components changed within a run")
        for key, value in values.items():
            if (not isinstance(value, dict) or set(value) != {"status", "comment", "cause"}
                    or not all(isinstance(item, str) for item in value.values())):
                raise ValueError("Expected RR status/comment/cause strings")
            rows = components.setdefault(key, [])
            previous = rows[-1] if rows else None
            if previous and all(previous[name] == item for name, item in value.items()):
                previous["end"] = last
            else:
                rows.append({"start": first, "end": last, **value})
        last_end = last
    return components


def rr_collect_year(year, session, runs=None):
    """Save all RR component LS states, including comments and causes."""
    if runs is None:
        runs = [row["run_number"] for row in cached_runs()
                if row["dataset"].startswith(f"/Muon0/Run{year}")]
    runs = list(runs)
    if any(type(run) is not int or run <= 0 for run in runs):
        raise ValueError("Expected positive integer Muon0 run numbers")
    targets = sorted(set(runs))
    records = {row["run_number"]: row for row in
               rr_datasets(session, f"/PromptReco/Collisions{year}/DQM")}
    for name in (f"/PromptReco/Commissioning{year}/DQM", "online"):
        missing = [run for run in targets if run not in records or records[run]["deleted"]]
        for first in range(0, len(missing), 100):
            for row in rr_datasets(session, name, missing[first:first+100]):
                previous = records.get(row["run_number"])
                if previous is None or (previous["deleted"] and not row["deleted"]):
                    records[row["run_number"]] = row
    records = sorted(records.values(), key=lambda record: record["run_number"])
    for index, record in enumerate(records, 1):
        query = {"run_number": record["run_number"], "dataset_name": record["rr_dataset"]}
        ranges = json_response(session.post(RR+"/lumisections/rr_lumisection_ranges", json=query,
                                             timeout=60, allow_redirects=False))
        record["components"] = rr_component_ranges(ranges)
        if index % 100 == 0 or index == len(records):
            print(f"RR {year}: {index}/{len(records)} runs", flush=True)
    ydir = RR_DATA / str(year)
    write_csv(ydir / "runs.csv", ("run_number", "rr_dataset", "deleted"), [
        dict(run_number=int(r["run_number"]), rr_dataset=str(r.get("rr_dataset", "")),
             deleted=bool(r.get("deleted", False)))
        for r in records
    ])
    for comp in ACTIVE_RR_COMPONENTS:
        crows = []
        for r in records:
            rn = int(r["run_number"])
            for iv in (r.get("components") or {}).get(comp, []):
                crows.append(dict(
                    run_number=rn,
                    start=int(iv["start"]),
                    end=int(iv["end"]),
                    status=str(iv["status"]),
                    comment=str(iv.get("comment", "")),
                ))
        write_csv(ydir / f"{comp}.csv", ("run_number", "start", "end", "status", "comment"), crows)
    return {"runs": records}


def selected_runs(years=None):
    cached = {row["run_number"] for row in cached_runs()
              if row["dataset"].startswith("/Muon0/Run20")
              and (not years or any(f"/Run{year}" in row["dataset"] for year in years))}
    if cached:
        return sorted(cached)
    paths = ([RR_DATA / str(year) / "runs.csv" for year in years] if years else
             sorted(RR_DATA.glob("[0-9][0-9][0-9][0-9]/runs.csv")))
    runs = set()
    for path in paths:
        if path.is_file():
            with path.open("r", newline="") as handle:
                runs.update(int(row["run_number"]) for row in csv.DictReader(handle))
    if runs:
        return sorted(runs)
    raise ValueError("Run RR metadata first or specify --runs; no Muon0 run list is available")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", choices=("dcs", "oms", "oms_runs", "rr", "muon", "golden", "special"))
    parser.add_argument("--years", type=int, nargs="+")
    parser.add_argument("--runs", type=int, nargs="+", help="OMS run selection")
    args = parser.parse_args()
    if args.runs and args.source not in ("oms", "oms_runs"):
        parser.error("--runs is for OMS collection; use --years for annual files")
    if args.runs and any(run <= 0 for run in args.runs):
        parser.error("Run numbers must be positive")
    setup_tls()
    if args.source == "dcs":
        dcs_collect(args.years or [2023, 2024, 2025, 2026])
    elif args.source == "muon":
        muon_collect(args.years or [2024, 2025, 2026])
    elif args.source == "golden":
        golden_collect(args.years or [2024, 2025, 2026])
    elif args.source == "special":
        special_collect(args.years or [2024, 2025, 2026])
    elif args.source == "rr":
        session = rr_session()
        for year in args.years or [2024, 2025, 2026]:
            rr_collect_year(year, session)
    elif args.source == "oms_runs":
        try:
            runs = list(dict.fromkeys(args.runs or selected_runs(args.years)))
        except (ValueError, OSError) as error:
            parser.error(str(error))
        from tsgauth.oidcauth import DeviceAuth
        auth = DeviceAuth("cmsoms-prod-public", target_client_id="cmsoms-prod")
        saved, failed = oms_collect_run_metadata(runs, requests.Session(), args.years, auth)
        print(f"OMS_RUNS: {saved} runs saved, {failed} skipped")
        if not saved:
            raise SystemExit(1)
        return
    else:
        try:
            runs = list(dict.fromkeys(args.runs or selected_runs(args.years)))
        except (ValueError, OSError) as error:
            parser.error(str(error))
        from tsgauth.oidcauth import DeviceAuth
        auth = DeviceAuth("cmsoms-prod-public", target_client_id="cmsoms-prod")
        saved, failed = oms_collect_runs(runs, requests.Session(), args.years, auth)
        print(f"OMS: {saved} runs saved, {failed} skipped")
        if not saved:
            raise SystemExit(1)
        return
    print(f"{args.source.upper()}: yearly JSON files saved")


if __name__ == "__main__":
    main()
