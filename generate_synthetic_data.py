#!/usr/bin/env python3
"""
Synthetic field data for the TinyML wildfire detector.

Writes gateway logs in exactly the format of sensor_data/FIRE_DETECTION_TEST_october_20.txt
(Timestamp / Sensor Node MAC / Central Node MAC / PMS / Temperature / Pressure / Humidity / Gas / WIND,
one reading per node every ~300 s), but for OUTDOOR field deployments: seasons, day/night cycles,
weather, different site types, and a catalogue of fire and non-fire ("nuisance") scenarios.

Outputs (in --out, default synthetic_data/):
  SYNTHETIC_FIRE_DETECTION_TEST_<month>_<day>_<NNN>.txt   gateway logs (same format as the real ones)
  fire_events.csv    one row per event (fire or nuisance): scenario, start/end time, affected nodes
  ground_truth.csv   one row per (event, node): when that node was affected (a reading is inside the
                     event if start_time <= Timestamp <= end_time). Fire rows (is_fire = 1) are the
                     training labels used by 01_data_preprocessing.ipynb
  manifest.csv       one row per file: train/val/test split, site, dates, nodes, scenarios

Fire scenarios (is_fire = 1)
  nearby_fire            fire close to a node: heavy smoke + strong heat, lighter smoke downwind
  small_fire_between     small fire between two distant nodes: faint smoke at both, no heat
  smouldering            low-temperature fire: sustained smoke + gas drop, almost no heat
  intermittent_plume     fire close to a node with a wandering plume: heat stays high, smoke comes and
                         goes in single readings (what happened on October 20)
  fast_grass_fire        wind-driven front crossing the network: short sharp spikes node after node,
                         the closest node may be destroyed (stops reporting)
  distant_wildfire_smoke smoke from a wildfire outside the network: slow rise at all nodes, no heat
                         (set DISTANT_SMOKE_IS_FIRE = False to treat it as non-fire)
Nuisance scenarios (is_fire = 0)
  highway_trucks   1-reading exhaust spikes (+ road dust), more at rush hour
  dust_storm       hours of coarse dust at all nodes (high PM10, low PM2.5/PM10)
  sun_heating      enclosure in direct sun: +8..25 C at midday, no smoke
  heat_wave        whole deployment 6..12 C hotter, very dry
  fog              early-morning fog: humidity ~100 %, optical PM sensor reads 20..80 (water droplets,
                   only once the air is close to saturation)
  rain             humidity ~100 %, cooling, particles washed out
  cold_front       sudden temperature drop + pressure jump
  idling_vehicle   30..120 min of moderate exhaust at one node, gas dip, no heat (hard negative)
  stuck_pm_sensor  PM frozen at a high value for the whole file
  dead_pm_sensor   PM always 0
  sensor_glitches  corrupted values, PM2.5 > PM10, null readings
  gateway_outage   all nodes silent for a while; node_dropout: one node silent for hours

Usage:  python generate_synthetic_data.py [--files 100] [--seed 7] [--out synthetic_data]
"""
import argparse
import csv
import math
import os
import sys
from datetime import datetime, timedelta

import numpy as np

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

STEP_S = 300                      # one reading per node every 5 minutes (as in the real logs)
STEPS_PER_HOUR = 3600 // STEP_S
YEAR = 2026
DISTANT_SMOKE_IS_FIRE = True
MIN_FIRE_START_H = 8              # fires start after the notebook's 5-hour warm-up (+ margin)

# Climate (Mediterranean / western-US wildfire region): monthly mean temperature and humidity
MONTH_T = [8, 9, 11, 14, 18, 22, 26, 26, 23, 17, 11, 8]
MONTH_RH = [75, 72, 68, 62, 55, 45, 38, 38, 45, 58, 70, 76]
MONTH_WEIGHT = [0.4, 0.4, 0.5, 0.7, 1.0, 1.4, 1.8, 1.8, 1.5, 1.1, 0.6, 0.4]   # more files in fire season
MONTH_NAME = ["january", "february", "march", "april", "may", "june", "july", "august", "september",
              "october", "november", "december"]

SITES = {   # background PM2.5 range (ug/m3), elevation range (m)
    "forest": dict(pm=(1, 5), elev=(200, 1500)),
    "grassland": dict(pm=(2, 8), elev=(0, 900)),
    "roadside": dict(pm=(5, 14), elev=(0, 600)),
    "farmland": dict(pm=(4, 12), elev=(0, 500)),
    "town_edge": dict(pm=(4, 12), elev=(0, 800)),
}
FIRE_SCENARIOS = ["nearby_fire", "small_fire_between", "smouldering", "intermittent_plume",
                  "fast_grass_fire", "distant_wildfire_smoke"]
NUISANCES = ["dust_storm", "sun_heating", "heat_wave", "fog", "rain", "cold_front", "idling_vehicle",
             "stuck_pm_sensor", "dead_pm_sensor", "sensor_glitches", "gateway_outage", "node_dropout"]
MAC_PREFIXES = ["7c:df:a1", "e8:f6:0a", "8c:bf:ea", "f4:12:fa"]


# ----------------------------------------------------------------------------- helpers
def ar1(rng, n, phi, sd):
    """AR(1) noise with stationary standard deviation sd."""
    e = rng.normal(0, sd * math.sqrt(1 - phi ** 2), n)
    x = np.empty(n)
    x[0] = rng.normal(0, sd)
    for i in range(1, n):
        x[i] = phi * x[i - 1] + e[i]
    return x


def rh_from_dewpoint(td, t):
    """Relative humidity (%) from dew point and temperature (Magnus formula)."""
    a, b = 17.625, 243.04
    return 100 * np.exp(a * td / (b + td) - a * t / (b + t))


def dewpoint_from_rh(rh, t):
    a, b = 17.625, 243.04
    g = np.log(np.clip(rh, 1, 100) / 100) + a * t / (b + t)
    return b * g / (a - g)


def profile(n, k0, grow, hold, decay, shape=1.5):
    """Event intensity 0..1: accelerating growth, plateau, linear decay (all in readings)."""
    k = np.arange(n) - k0
    i = np.zeros(n)
    up = (k >= 0) & (k < grow)
    i[up] = (k[up] / max(grow, 1)) ** shape
    i[(k >= grow) & (k < grow + hold)] = 1.0
    dn = (k >= grow + hold) & (k < grow + hold + decay)
    i[dn] = 1 - (k[dn] - grow - hold) / max(decay, 1)
    return i


def random_mac(rng, prefix=None):
    prefix = prefix or MAC_PREFIXES[rng.integers(len(MAC_PREFIXES))]
    return prefix + ":" + ":".join(f"{v:02x}" for v in rng.integers(0, 256, 3))


# ----------------------------------------------------------------------------- one deployment file
class Deployment:
    def __init__(self, rng, idx, fire_plan, nuisance_plan):
        self.rng, self.idx = rng, idx
        month = int(rng.choice(12, p=np.array(MONTH_WEIGHT) / sum(MONTH_WEIGHT)))
        day = int(rng.integers(1, 29))
        self.start = datetime(YEAR, month + 1, day, int(rng.integers(0, 24)), int(rng.integers(0, 60)),
                              int(rng.integers(0, 60)))
        self.hours = float(rng.uniform(24, 48))
        self.n = int(self.hours * STEPS_PER_HOUR)
        self.month = month
        self.site = str(rng.choice(list(SITES)))
        if "highway_trucks" in nuisance_plan:
            self.site = "roadside"
        self.n_nodes = int(rng.integers(4, 9))
        self.macs = []
        while len(self.macs) < self.n_nodes:
            m = random_mac(rng)
            if m not in self.macs:
                self.macs.append(m)
        self.central = random_mac(rng)
        self.place_nodes()
        self.fire_plan, self.nuisance_plan = fire_plan, nuisance_plan
        self.events, self.truth = [], []
        self.t_abs = np.array([self.start + timedelta(seconds=k * STEP_S) for k in range(self.n)])
        self.hour = np.array([t.hour + t.minute / 60 for t in self.t_abs])
        self.wind_dir = float(rng.uniform(0, 2 * math.pi))     # hidden real wind (sensor reports 0 m/s)

    def place_nodes(self):
        rng = self.rng
        size = rng.uniform(500, 1500)                           # network spread (m)
        pos = []
        while len(pos) < self.n_nodes:
            p = rng.uniform(0, size, 2)
            if all(np.hypot(*(p - q)) > 80 for q in pos):
                pos.append(p)
        self.pos = np.array(pos)

    def k_of_hour(self, h):
        return int(h * STEPS_PER_HOUR)

    # ---------------------------------------------------------------- weather and sensor baselines
    def weather(self):
        rng, n = self.rng, self.n
        heat_wave = "heat_wave" in self.nuisance_plan
        t_mean = MONTH_T[self.month] + rng.normal(0, 3) + (rng.uniform(6, 12) if heat_wave else 0)
        rh_mean = MONTH_RH[self.month] + rng.normal(0, 6) - (rng.uniform(15, 25) if heat_wave else 0)
        rh_mean = float(np.clip(rh_mean, 12, 90))
        amp = rng.uniform(4, 9)
        days = np.array([(t - self.start).days for t in self.t_abs])
        cloud = rng.uniform(0.2, 1.0, days.max() + 2)[days]      # 1 = clear sky (full day/night swing)
        self.cloud = cloud
        t_site = (t_mean + amp * cloud * np.sin(2 * np.pi * (self.hour - 9) / 24)
                  + ar1(rng, n, 0.998, 2.0))
        td0 = dewpoint_from_rh(rh_mean, t_mean)
        td_site = td0 + ar1(rng, n, 0.997, 1.5)
        elev = rng.uniform(*SITES[self.site]["elev"])
        p_site = (101325 * math.exp(-elev / 8434) + ar1(rng, n, 0.9995, 450)
                  + 80 * np.cos(4 * np.pi * (self.hour - 10) / 24))
        self.t_site, self.td_site, self.p_site = t_site, td_site, p_site
        # ambient PM changes are regional: every node sees the same slow ups and downs
        self.pm_regional = np.exp(ar1(rng, n, 0.995, 0.25))
        self.elev = elev

    def baselines(self):
        """Per-node clean signals, plus empty arrays that events add to."""
        rng, n, N = self.rng, self.n, self.n_nodes
        pm_lo, pm_hi = SITES[self.site]["pm"]
        self.node = []
        for j in range(N):
            d = {}
            d["dT"] = np.zeros(n)                     # added heat (fire, sun)
            d["T"] = self.t_site + rng.normal(0, 0.7) + ar1(rng, n, 0.9, 0.15)
            d["td"] = self.td_site + rng.normal(0, 0.8)
            d["P"] = self.p_site + rng.normal(0, 40)
            d["R0"] = rng.uniform(4e6, 12e6)          # BME680 clean-air gas resistance
            d["logR_drift"] = ar1(rng, n, 0.998, 0.12)
            inversion = 1 + 0.35 * np.exp(-((self.hour - 6) % 24) / 4)   # morning inversion bump
            d["pm25_bg"] = (rng.uniform(pm_lo, pm_hi) * self.pm_regional * np.exp(ar1(rng, n, 0.95, 0.12))
                            * inversion)
            d["bg_coarse"] = rng.uniform(1.1, 1.8)
            d["bg_fine1"] = rng.uniform(0.5, 0.8)
            d["smoke"] = np.zeros(n)                  # fine smoke/exhaust/fog PM2.5 (ug/m3)
            d["dust10"] = np.zeros(n)                 # coarse dust PM10 (ug/m3)
            d["dust_ratio"] = rng.uniform(0.2, 0.45)  # PM2.5/PM10 of mineral dust seen by a PMS5003
            d["gas_drop"] = np.zeros(n)               # 0..0.85 fractional drop of gas resistance
            d["washout"] = np.ones(n)                 # rain removes particles
            d["fog"] = np.zeros(n)                    # 0..1 -> humidity pushed to ~100 %
            d["fog_pm"] = np.zeros(n)                 # droplet "PM" the optical sensor would see in saturated air
            d["alive"] = np.ones(n, bool)             # False = node destroyed / not reporting
            d["silent"] = np.zeros(n, bool)           # outage: no blocks written
            d["pm_mode"] = None                       # stuck / dead PM sensor
            self.node.append(d)

    # ---------------------------------------------------------------- bookkeeping for labels
    def add_event(self, scenario, is_fire, k0, k1, nodes, detail):
        eid = f"E{len(self.events) + 1}"
        k0, k1 = max(0, k0), min(self.n - 1, k1)
        self.events.append(dict(event_id=eid, scenario=scenario, is_fire=int(is_fire),
                                start_time=self.t_abs[k0], end_time=self.t_abs[k1],
                                nodes=";".join(self.macs[j] for j in nodes), detail=detail))
        return eid

    def add_truth(self, eid, scenario, is_fire, j, mask):
        """One ground-truth row per node: first..last reading where the node was affected."""
        idx = np.where(mask)[0]
        if len(idx) == 0:
            return
        self.truth.append(dict(event_id=eid, scenario=scenario, is_fire=int(is_fire), MAC=self.macs[j],
                               start_time=self.t_abs[idx[0]],
                               end_time=self.t_abs[idx[-1]] + timedelta(seconds=STEP_S - 1)))

    def fire_window(self, total_steps):
        lo = self.k_of_hour(MIN_FIRE_START_H)
        hi = self.n - total_steps - STEPS_PER_HOUR
        if hi <= lo:
            return None
        return int(self.rng.integers(lo, hi))

    def plume(self, src):
        """Smoke coupling 0..1 of each node to a source at src (distance + wind direction)."""
        v = self.pos - src
        d = np.hypot(v[:, 0], v[:, 1]) + 1
        ang = np.arctan2(v[:, 1], v[:, 0])
        downwind = np.exp(2.2 * (np.cos(ang - self.wind_dir) - 1))      # 1 downwind, ~0.01 upwind
        ls = self.rng.uniform(150, 450)
        return d, np.exp(-d / ls) * (0.15 + 0.85 * downwind)

    def flicker(self, p_on):
        """Plume meander: is the smoke at the node in this reading? (persistent on/off states)"""
        on = np.empty(self.n, bool)
        state = self.rng.random() < p_on
        for i in range(self.n):
            stay = 0.55
            if self.rng.random() > stay:
                state = self.rng.random() < p_on
            on[i] = state
        return on

    # ---------------------------------------------------------------- fire scenarios
    def fire(self, scenario):
        rng = self.rng
        if scenario == "nearby_fire":
            g, h, dcy = (int(rng.uniform(3, 9)), int(rng.uniform(6, 24)), int(rng.uniform(4, 12)))
            k0 = self.fire_window(g + h + dcy)
            if k0 is None:
                return
            near = int(rng.integers(self.n_nodes))
            src = self.pos[near] + rng.uniform(-60, 60, 2)
            dist, cpl = self.plume(src)
            cpl = cpl / cpl[near]
            I = profile(self.n, k0, g, h, dcy) * np.exp(ar1(rng, self.n, 0.7, 0.3))
            peak_pm, peak_dt = rng.uniform(250, 1500), rng.uniform(30, 60)
            nodes = []
            eid = self.add_event(scenario, 1, k0, k0 + g + h + dcy, [], "")
            for j, d in enumerate(self.node):
                smoke = peak_pm * I * min(1.0, cpl[j]) * np.where(self.flicker(0.85 if j == near else 0.6), 1, 0.15)
                heat = peak_dt * I * math.exp(-dist[j] / 35)
                d["smoke"] += smoke
                d["dT"] += heat
                d["gas_drop"] = np.maximum(d["gas_drop"], 0.7 * np.clip(smoke / 400, 0, 1))
                aff = (smoke >= 8) | (heat >= 3)
                if aff.any():
                    nodes.append(j)
                self.add_truth(eid, scenario, 1, j, aff)
            self.events[-1]["nodes"] = ";".join(self.macs[j] for j in nodes)
            self.events[-1]["detail"] = f"peak PM2.5~{peak_pm:.0f}, heat up to +{peak_dt * math.exp(-dist[near] / 35):.0f}C at closest node"

        elif scenario == "small_fire_between":
            g, h, dcy = int(rng.uniform(4, 12)), int(rng.uniform(6, 24)), int(rng.uniform(4, 8))
            k0 = self.fire_window(g + h + dcy)
            if k0 is None:
                return
            dmat = np.hypot(*(self.pos[:, None, :] - self.pos[None, :, :]).transpose(2, 0, 1))
            a, b = np.unravel_index(np.argmax(dmat), dmat.shape)            # the two farthest nodes
            src = (self.pos[a] + self.pos[b]) / 2 + rng.normal(0, 30, 2)
            I = profile(self.n, k0, g, h, dcy) * np.exp(ar1(rng, self.n, 0.8, 0.25))
            eid = self.add_event(scenario, 1, k0, k0 + g + h + dcy, [a, b],
                                 f"fire midway between nodes {dmat[a, b]:.0f} m apart; faint smoke only")
            for j, d in enumerate(self.node):
                target = rng.uniform(18, 55) if j in (a, b) else rng.uniform(0, 6)
                smoke = target * I * np.where(self.flicker(0.8), 1, 0.4)
                d["smoke"] += smoke
                d["gas_drop"] = np.maximum(d["gas_drop"], rng.uniform(0.04, 0.15) * I * (j in (a, b)))
                if j in (a, b):
                    self.add_truth(eid, scenario, 1, j, smoke >= 8)

        elif scenario == "smouldering":
            g, h, dcy = int(rng.uniform(12, 36)), int(rng.uniform(24, 72)), int(rng.uniform(6, 15))
            k0 = self.fire_window(g + h + dcy)
            if k0 is None:
                return
            near = int(rng.integers(self.n_nodes))
            src = self.pos[near] + rng.uniform(-80, 80, 2)
            dist, cpl = self.plume(src)
            cpl = cpl / cpl[near]
            I = profile(self.n, k0, g, h, dcy, shape=1.0) * np.exp(ar1(rng, self.n, 0.85, 0.25))
            peak = rng.uniform(60, 400)
            eid = self.add_event(scenario, 1, k0, k0 + g + h + dcy, [near],
                                 f"low-temperature fire, peak PM2.5~{peak:.0f}, no flames/heat")
            for j, d in enumerate(self.node):
                smoke = peak * I * min(1.0, cpl[j])
                d["smoke"] += smoke
                d["dT"] += rng.uniform(0, 1.5) * I * (j == near)
                d["gas_drop"] = np.maximum(d["gas_drop"], rng.uniform(0.3, 0.6) * np.clip(smoke / peak, 0, 1))
                self.add_truth(eid, scenario, 1, j, smoke >= 8)

        elif scenario == "intermittent_plume":
            g, h, dcy = int(rng.uniform(3, 8)), int(rng.uniform(12, 48)), int(rng.uniform(4, 10))
            k0 = self.fire_window(g + h + dcy)
            if k0 is None:
                return
            near = list(rng.choice(self.n_nodes, size=min(self.n_nodes, int(rng.integers(1, 4))), replace=False))
            I = profile(self.n, k0, g, h, dcy) * np.exp(ar1(rng, self.n, 0.9, 0.15))
            eid = self.add_event(scenario, 1, k0, k0 + g + h + dcy, near,
                                 "fire close to the node(s): heat stays high, smoke only in single readings")
            for j in near:
                d = self.node[j]
                heat = rng.uniform(15, 40) * I
                on = rng.random(self.n) < rng.uniform(0.2, 0.4)                   # plume hits ~1 reading in 3-5
                smoke = rng.uniform(80, 600) * I * on * np.exp(rng.normal(0, 0.4, self.n))
                d["dT"] += heat
                d["smoke"] += smoke
                d["gas_drop"] = np.maximum(d["gas_drop"], 0.5 * np.clip(smoke / 300, 0, 1))
                self.add_truth(eid, scenario, 1, j, (heat >= 3) | (smoke >= 8))

        elif scenario == "fast_grass_fire":
            speed_m_per_step = rng.uniform(25, 250)                   # metres per reading = 0.3 .. 3 km/h
            phi = rng.uniform(0, 2 * math.pi)
            axis = np.array([math.cos(phi), math.sin(phi)])
            proj = self.pos @ axis
            span = int((proj.max() - proj.min()) / speed_m_per_step) + 12
            k0 = self.fire_window(span + 12)
            if k0 is None:
                return
            eid = self.add_event(scenario, 1, k0, k0 + span + 12, list(range(self.n_nodes)),
                                 f"front moving {speed_m_per_step * 12 / 1000:.1f} km/h across the network")
            for j, d in enumerate(self.node):
                hit = k0 + int((proj[j] - proj.min()) / speed_m_per_step)
                k = np.arange(self.n) - hit
                off = abs(rng.normal(0, 25))                                       # how close the front passes
                heat = rng.uniform(20, 70) * math.exp(-off / 30) * np.exp(-0.5 * (k / rng.uniform(1.0, 2.0)) ** 2)
                spike = rng.uniform(300, 1500) * np.exp(-0.5 * (k / rng.uniform(1.5, 3.0)) ** 2)
                resid = rng.uniform(15, 80) * np.where(k > 0, np.exp(-np.clip(k, 0, None) / rng.uniform(4, 12)), 0)
                lead = rng.uniform(10, 60) * np.where((k < 0) & (k > -6), np.exp(k / 2.0), 0)   # smoke ahead of the front
                smoke = spike + resid + lead
                d["dT"] += heat
                d["smoke"] += smoke
                d["gas_drop"] = np.maximum(d["gas_drop"], 0.75 * np.clip(smoke / 500, 0, 1))
                self.add_truth(eid, scenario, 1, j, (smoke >= 8) | (heat >= 3))
                if heat.max() > 50 and rng.random() < 0.4:                         # node destroyed by the flames
                    d["alive"][hit + 1:] = False
                    self.events[-1]["detail"] += f"; node {self.macs[j]} destroyed"

        elif scenario == "distant_wildfire_smoke":
            g, h, dcy = int(rng.uniform(24, 60)), int(rng.uniform(36, 144)), int(rng.uniform(24, 48))
            lo = self.k_of_hour(MIN_FIRE_START_H)
            if self.n - lo < g + 12:
                return
            k0 = int(rng.integers(lo, self.n - g - 12))
            I = profile(self.n, k0, g, h, dcy, shape=1.0) * np.exp(ar1(rng, self.n, 0.97, 0.15))
            peak = rng.uniform(30, 200)
            eid = self.add_event(scenario, int(DISTANT_SMOKE_IS_FIRE), k0, k0 + g + h + dcy,
                                 list(range(self.n_nodes)), f"wildfire outside the network, PM2.5 up to ~{peak:.0f}")
            for j, d in enumerate(self.node):
                smoke = peak * rng.uniform(0.7, 1.3) * I
                d["smoke"] += smoke
                d["gas_drop"] = np.maximum(d["gas_drop"], rng.uniform(0.05, 0.2) * I)
                self.add_truth(eid, scenario, int(DISTANT_SMOKE_IS_FIRE), j, smoke >= 15)

    # ---------------------------------------------------------------- nuisance scenarios
    def nuisance(self, scenario):
        rng, n = self.rng, self.n
        all_nodes = list(range(self.n_nodes))
        if scenario == "highway_trucks":
            road = list(rng.choice(self.n_nodes, size=min(self.n_nodes, int(rng.integers(1, 3))), replace=False))
            eid = self.add_event(scenario, 0, 0, n - 1, road, "node(s) next to a highway")
            for j in road:
                d = self.node[j]
                d["pm25_bg"] += rng.uniform(5, 15)
                rush = ((self.hour >= 7) & (self.hour < 9.5)) | ((self.hour >= 16) & (self.hour < 19))
                night = (self.hour < 5) | (self.hour >= 22)
                lam = np.where(rush, rng.uniform(0.25, 0.5), np.where(night, 0.03, rng.uniform(0.08, 0.2)))
                spikes = rng.random(n) < lam
                amp = np.exp(rng.normal(math.log(60), 0.8, n)) * spikes
                d["smoke"] += amp
                road_dust = spikes & (rng.random(n) < 0.4)
                d["dust10"] += road_dust * rng.uniform(30, 300, n)
                d["gas_drop"] = np.maximum(d["gas_drop"], spikes * rng.uniform(0.02, 0.1, n))
                self.add_truth(eid, scenario, 0, j, spikes)

        elif scenario == "dust_storm":
            g, h, dcy = int(rng.uniform(6, 18)), int(rng.uniform(24, 96)), int(rng.uniform(6, 18))
            k0 = int(rng.integers(0, max(1, n - g - 12)))
            I = profile(n, k0, g, h, dcy, shape=1.0) * np.exp(ar1(rng, n, 0.6, 0.35))
            peak = rng.uniform(150, 900)
            eid = self.add_event(scenario, 0, k0, k0 + g + h + dcy, all_nodes, f"PM10 up to ~{peak:.0f}")
            for j, d in enumerate(self.node):
                dust = peak * rng.uniform(0.7, 1.3) * I
                d["dust10"] += dust
                d["td"] -= 6 * I                                  # dry air
                self.add_truth(eid, scenario, 0, j, dust >= 50)

        elif scenario == "sun_heating":
            sunny = list(rng.choice(self.n_nodes, size=min(self.n_nodes, int(rng.integers(1, 3))), replace=False))
            eid = self.add_event(scenario, 0, 0, n - 1, sunny, "enclosure(s) in direct sun around midday")
            for j in sunny:
                peak = rng.uniform(8, 25)
                bump = peak * self.cloud * np.clip(np.sin(np.pi * (self.hour - 9.5) / 7), 0, None) ** 1.5
                self.node[j]["dT"] += bump
                self.add_truth(eid, scenario, 0, j, bump >= 3)

        elif scenario == "heat_wave":                               # applied in weather(); record only
            self.add_event(scenario, 0, 0, n - 1, all_nodes, "6-12 C hotter than normal, very dry")

        elif scenario == "fog":
            mornings = [k for k in range(n) if abs(self.hour[k] - 3.0) < 1e-9 or
                        (self.hour[k] >= 3 and self.hour[k] < 3 + 1 / STEPS_PER_HOUR)]
            if not mornings:
                return
            k0 = int(rng.choice(mornings))
            g, h, dcy = 12, int(rng.uniform(24, 48)), 18
            I = profile(n, k0, g, h, dcy, shape=1.0)
            eid = self.add_event(scenario, 0, k0, k0 + g + h + dcy, all_nodes, "early-morning fog")
            for j, d in enumerate(self.node):
                d["fog"] = np.maximum(d["fog"], I)
                # droplets only form near saturation: the PM they cause is added in readings() from the humidity
                d["fog_pm"] += rng.uniform(20, 80) * (I > 0) * np.exp(ar1(rng, n, 0.8, 0.2))
                self.add_truth(eid, scenario, 0, j, I >= 0.5)

        elif scenario == "rain":
            k0 = int(rng.integers(0, n - 12))
            g, h, dcy = 3, int(rng.uniform(12, 48)), 12
            I = profile(n, k0, g, h, dcy, shape=1.0)
            eid = self.add_event(scenario, 0, k0, k0 + g + h + dcy, all_nodes, "rain shower")
            for j, d in enumerate(self.node):
                d["fog"] = np.maximum(d["fog"], 0.9 * I)
                d["T"] -= rng.uniform(2, 6) * I
                d["washout"] *= 1 - 0.75 * I
                self.add_truth(eid, scenario, 0, j, I > 0.1)

        elif scenario == "cold_front":
            k0 = int(rng.integers(0, n - 24))
            ramp = np.clip((np.arange(n) - k0) / rng.uniform(12, 24), 0, 1)
            drop = rng.uniform(6, 12)
            eid = self.add_event(scenario, 0, k0, min(n - 1, k0 + 24), all_nodes, f"temperature drops {drop:.0f} C")
            for j, d in enumerate(self.node):
                d["T"] -= drop * ramp
                d["P"] += rng.uniform(300, 700) * ramp
                d["td"] -= 2 * ramp
                self.add_truth(eid, scenario, 0, j, (ramp > 0) & (ramp < 1))

        elif scenario == "idling_vehicle":
            j = int(rng.integers(self.n_nodes))
            dur = int(rng.uniform(6, 24))
            k0 = int(rng.integers(0, n - dur))
            I = profile(n, k0, 1, dur, 1, shape=1.0)
            eid = self.add_event(scenario, 0, k0, k0 + dur + 1, [j], "vehicle/generator idling next to the node")
            d = self.node[j]
            fake = rng.uniform(20, 70) * I * np.exp(rng.normal(0, 0.1, n))
            d["smoke"] += fake
            d["gas_drop"] = np.maximum(d["gas_drop"], rng.uniform(0.1, 0.25) * I)
            self.add_truth(eid, scenario, 0, j, fake >= 8)

        elif scenario == "stuck_pm_sensor":
            j = int(rng.integers(self.n_nodes))
            self.node[j]["pm_mode"] = ("stuck", rng.uniform(60, 160))
            eid = self.add_event(scenario, 0, 0, n - 1, [j], "PM sensor frozen at a high value")
            self.add_truth(eid, scenario, 0, j, np.ones(n, bool))

        elif scenario == "dead_pm_sensor":
            j = int(rng.integers(self.n_nodes))
            self.node[j]["pm_mode"] = ("dead", 0)
            eid = self.add_event(scenario, 0, 0, n - 1, [j], "PM sensor always reads 0")
            self.add_truth(eid, scenario, 0, j, np.ones(n, bool))

        elif scenario == "sensor_glitches":
            self.glitch_rate = rng.uniform(0.001, 0.004)
            self.null_rate = rng.uniform(0.005, 0.03)
            self.add_event(scenario, 0, 0, n - 1, all_nodes,
                           f"corrupted values ~{self.glitch_rate:.1%}, null readings ~{self.null_rate:.1%}")

        elif scenario == "gateway_outage":
            dur = int(rng.uniform(2, 4)) if rng.random() < 0.8 else int(rng.uniform(12, 24))
            k0 = int(rng.integers(0, n - dur))
            self.add_event(scenario, 0, k0, k0 + dur, all_nodes, f"no data for {dur * 5} min")
            for d in self.node:
                d["silent"][k0:k0 + dur] = True

        elif scenario == "node_dropout":
            j = int(rng.integers(self.n_nodes))
            dur = int(rng.uniform(12, 72))
            k0 = int(rng.integers(0, n - dur))
            self.add_event(scenario, 0, k0, k0 + dur, [j], f"node silent for {dur * 5} min")
            self.node[j]["silent"][k0:k0 + dur] = True

    # ---------------------------------------------------------------- sensor readings -> log blocks
    def readings(self):
        rng, n = self.rng, self.n
        glitch = getattr(self, "glitch_rate", 0.0002)
        nulls = getattr(self, "null_rate", 0.003)
        blocks = []
        for j, d in enumerate(self.node):
            T = d["T"] + d["dT"]
            td = np.minimum(d["td"] + d["fog"] * (d["T"] - 0.3 - d["td"]), d["T"] - 0.05)  # fog/rain: td -> T
            RH = rh_from_dewpoint(td, T) + rng.normal(0, 0.15, n)
            P = d["P"] + rng.normal(0, 3, n)
            logR = (math.log(d["R0"]) + d["logR_drift"] - 0.004 * (RH - 50) + rng.normal(0, 0.012, n)
                    + np.log1p(-np.clip(d["gas_drop"], 0, 0.85)))
            gas = np.exp(logR)
            # optical PM sensors count water droplets: fog PM appears only at RH > ~93 % (steeply towards 100 %),
            # and damp air makes background particles swell a little
            droplets = d["fog_pm"] * np.clip((RH - 93) / 6, 0, 1) ** 1.5
            swell = 1 + 0.5 * np.clip((RH - 85) / 15, 0, 1) ** 2
            smoke = d["smoke"] + droplets
            bg25 = d["pm25_bg"] * swell
            fine = (bg25 + smoke) * d["washout"]
            dust10 = d["dust10"] * d["washout"]
            pm25 = fine + dust10 * d["dust_ratio"]
            pm10 = bg25 * d["bg_coarse"] * d["washout"] + smoke * rng.uniform(1.05, 1.25) * d["washout"] + dust10
            pm1 = bg25 * d["bg_fine1"] * d["washout"] + smoke * rng.uniform(0.55, 0.75) * d["washout"] \
                + dust10 * d["dust_ratio"] * 0.3
            # PMS5003 behaviour: integer counts, noisy at low values, soft saturation above ~1000
            sat = lambda x: np.where(x > 1000, 1000 + (x - 1000) * 0.35, x)
            pm1, pm25, pm10 = (sat(np.clip(rng.poisson(np.clip(x, 0, 5e4)) * 1.0, 0, None)) for x in (pm1, pm25, pm10))
            pm25 = np.maximum(pm25, pm1)
            pm10 = np.maximum(pm10, pm25)
            if d["pm_mode"] and d["pm_mode"][0] == "stuck":
                c = d["pm_mode"][1]
                pm25 = np.round(c + rng.normal(0, 2, n))
                pm1, pm10 = np.round(pm25 * 0.65), np.round(pm25 * 1.1)
            elif d["pm_mode"] and d["pm_mode"][0] == "dead":
                pm1 = pm25 = pm10 = np.zeros(n)
            atm = lambda x: np.round(x * (1 - 0.33 * np.clip(x / 150, 0, 1)))  # "atmospheric" PMS values
            wind_dir = np.clip(60 + ar1(rng, n, 0.95, 35), 0, 130)              # sensor reports 0 m/s
            phase = float(rng.uniform(0, 20))                                   # nodes report ~10 s apart
            for k in range(n):
                # reading k belongs to slot [t_abs[k], t_abs[k] + 300 s): small jitter, never leaves the slot
                t_node = self.t_abs[k] + timedelta(seconds=phase + min(abs(float(rng.normal(0, 3))), 40.0))
                if not d["alive"][k] or d["silent"][k] or rng.random() < 0.008:   # destroyed / outage / missed
                    continue
                if rng.random() < nulls:
                    blocks.append((t_node, self.macs[j], None))
                    continue
                vals = dict(pms=[int(pm1[k]), int(pm25[k]), int(pm10[k]),
                                 int(atm(pm1[k])), int(atm(pm25[k])), int(atm(pm10[k]))],
                            T=float(np.clip(T[k], -40, 85)), P=float(P[k]), RH=float(np.clip(RH[k], 0, 100)),
                            gas=float(max(gas[k], 2e4)), wd=float(wind_dir[k]))
                if rng.random() < glitch:
                    self.corrupt(vals)
                blocks.append((t_node, self.macs[j], vals))
        blocks.sort(key=lambda b: b[0])
        return blocks

    def corrupt(self, v):
        kind = self.rng.integers(6)
        if kind == 0:
            v["pms"][int(self.rng.integers(3))] = int(self.rng.choice([65535, 5000, int(self.rng.uniform(4000, 60000))]))
        elif kind == 1:
            v["pms"][1], v["pms"][2] = v["pms"][2] + int(self.rng.uniform(5, 50)), v["pms"][1]   # PM2.5 > PM10
        elif kind == 2:
            v["P"] = 0.0
        elif kind == 3:
            v["RH"] = float(self.rng.uniform(100.5, 140))
        elif kind == 4:
            v["T"] = float(self.rng.choice([0.0, -40.0]))
        else:
            v["gas"] = 0.0

    def write(self, out_dir, blocks):
        fname = f"SYNTHETIC_FIRE_DETECTION_TEST_{MONTH_NAME[self.start.month - 1]}_{self.start.day}_{self.idx:03d}.txt"
        lines = []
        for t, mac, v in blocks:
            lines.append(f"\nTimestamp: {t:%Y-%m-%d %H:%M:%S}\nSensor Node MAC: {mac}\nCentral Node MAC: {self.central}\n")
            if v is None:
                lines.append("PMS: null, null, null, null, null, null\nTemperature: null\nPressure: null\n"
                             f"Humidity: null\nGas: null\nWIND: 0.00, {self.rng.uniform(0, 130):.2f}\n\n")
            else:
                p = v["pms"]
                lines.append(f"PMS: {p[0]}, {p[1]}, {p[2]}, {p[3]}, {p[4]}, {p[5]}\n"
                             f"Temperature: {v['T']:.2f}\nPressure: {v['P']:.2f}\nHumidity: {v['RH']:.2f}\n"
                             f"Gas: {v['gas']:.2f}\nWIND: 0.00, {v['wd']:.2f}\n\n")
        with open(os.path.join(out_dir, fname), "w", encoding="ascii", newline="\n") as f:
            f.write("".join(lines))
        return fname


# ----------------------------------------------------------------------------- plan + main
def plan_files(rng, n_files):
    """Cycle through every scenario so each appears many times; ~75 % of files contain a fire."""
    plans = []
    fire_cycle = list(FIRE_SCENARIOS)
    nuis_cycle = list(NUISANCES)
    rng.shuffle(fire_cycle)
    rng.shuffle(nuis_cycle)
    fi = ni = 0
    for i in range(n_files):
        fires = []
        if i % 4 != 3:                                   # 3 of every 4 files have a fire
            fires.append(fire_cycle[fi % len(fire_cycle)])
            fi += 1
            if rng.random() < 0.2:                       # sometimes a second fire
                fires.append(fire_cycle[fi % len(fire_cycle)])
                fi += 1
        nuis = []
        for _ in range(int(rng.integers(1, 4))):
            nuis.append(nuis_cycle[ni % len(nuis_cycle)])
            ni += 1
        if rng.random() < 0.3:
            nuis.append("highway_trucks")
        if rng.random() < 0.5:
            nuis.append("sensor_glitches")
        plans.append((fires, sorted(set(nuis))))
    return plans


def assign_splits(rng, rows, frac_val=0.15, frac_test=0.15):
    """Whole files go to one split; stratified by the file's first fire scenario."""
    groups = {}
    for r in rows:
        groups.setdefault(r["primary"], []).append(r)
    for g in groups.values():
        rng.shuffle(g)
        n = len(g)
        n_te = max(1, round(n * frac_test)) if n >= 3 else 0
        n_va = max(1, round(n * frac_val)) if n >= 3 else 0
        for i, r in enumerate(g):
            r["split"] = "test" if i < n_te else "val" if i < n_te + n_va else "train"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--files", type=int, default=100)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "synthetic_data"))
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    os.makedirs(args.out, exist_ok=True)
    for f in os.listdir(args.out):                         # regenerate from scratch
        if f.startswith("SYNTHETIC_") or f in ("fire_events.csv", "ground_truth.csv", "manifest.csv"):
            os.remove(os.path.join(args.out, f))

    events, truth, manifest = [], [], []
    total = 0
    for i, (fires, nuis) in enumerate(plan_files(rng, args.files), start=1):
        dep = Deployment(rng, i, fires, nuis)
        dep.weather()
        dep.baselines()
        for s in nuis:
            dep.nuisance(s)
        for s in fires:
            dep.fire(s)
        blocks = dep.readings()
        fname = dep.write(args.out, blocks)
        total += len(blocks)
        for e in dep.events:
            events.append(dict(file=fname, **e))
        for t in dep.truth:
            truth.append(dict(file=fname, **t))
        manifest.append(dict(file=fname, split="", site=dep.site, start_time=dep.t_abs[0], end_time=dep.t_abs[-1],
                             n_nodes=dep.n_nodes, n_readings=len(blocks), elevation_m=round(dep.elev),
                             fire_scenarios=";".join(e["scenario"] for e in dep.events if e["is_fire"]),
                             nuisance_scenarios=";".join(e["scenario"] for e in dep.events if not e["is_fire"]),
                             primary=fires[0] if fires else "no_fire"))
        print(f"{fname}: {len(blocks):5d} readings, {dep.n_nodes} nodes, {dep.site:9s} "
              f"fires={fires or '-'} nuisances={nuis}")

    assign_splits(rng, manifest)
    fmt = lambda v: v.strftime("%Y-%m-%d %H:%M:%S") if isinstance(v, datetime) else v

    def save(name, rows, cols):
        with open(os.path.join(args.out, name), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
            w.writeheader()
            for r in rows:
                w.writerow({k: fmt(r.get(k)) for k in cols})

    save("fire_events.csv", events, ["file", "event_id", "scenario", "is_fire", "start_time", "end_time", "nodes", "detail"])
    save("ground_truth.csv", truth, ["file", "MAC", "event_id", "scenario", "is_fire", "start_time", "end_time"])
    save("manifest.csv", manifest, ["file", "split", "site", "start_time", "end_time", "n_nodes", "n_readings",
                                    "elevation_m", "fire_scenarios", "nuisance_scenarios"])
    n_fire = sum(e["is_fire"] for e in events)
    print(f"\n{len(manifest)} files, {total:,} readings, {n_fire} fire events, {len(events) - n_fire} nuisance events")
    for s in ("train", "val", "test"):
        m = [r for r in manifest if r["split"] == s]
        print(f"  {s:5s}: {len(m)} files, {sum(1 for r in m if r['fire_scenarios'])} with fire")
    print(f"Written to {args.out}")


if __name__ == "__main__":
    main()
