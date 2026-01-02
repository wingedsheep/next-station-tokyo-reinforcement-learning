"""
Next Station: Tokyo - Game Implementation
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


class Symbol(Enum):
    CIRCLE = 0
    TRIANGLE = 1
    SQUARE = 2
    PENTAGON = 3


class CardType(Enum):
    SYMBOL = 0
    JOKER = 1
    SPLIT = 2


class SharedObjective(Enum):
    TOURIST_STAMPS_4 = 0
    INTERCHANGE_4_LINES = 1
    ALL_LOOP_STATIONS = 2
    ALL_13_DISTRICTS = 3
    ALL_CENTRAL_STATIONS = 4


@dataclass
class Card:
    card_type: CardType
    symbol: Optional[Symbol] = None
    is_pink: bool = False

    def get_valid_symbols(self) -> list[Symbol]:
        if self.card_type == CardType.JOKER:
            return list(Symbol)
        elif self.card_type == CardType.SYMBOL and self.symbol:
            return [self.symbol]
        return []


@dataclass
class Station:
    id: int
    row: int
    col: int
    symbol: Symbol
    district: int
    on_central_loop: bool = False
    is_departure: bool = False
    departure_color: Optional[str] = None


@dataclass
class SubwayLine:
    color: str
    stations: list[int] = field(default_factory=list)
    sections: list[tuple[int, int]] = field(default_factory=list)

    def add_section(self, from_id: int, to_id: int):
        if from_id not in self.stations:
            self.stations.append(from_id)
        if to_id not in self.stations:
            self.stations.append(to_id)
        self.sections.append((from_id, to_id))

    def get_endpoints(self) -> list[int]:
        if not self.sections:
            return self.stations[:1] if self.stations else []
        counts = {}
        for a, b in self.sections:
            counts[a] = counts.get(a, 0) + 1
            counts[b] = counts.get(b, 0) + 1
        endpoints = [s for s, c in counts.items() if c == 1]
        return endpoints if endpoints else self.stations[:1]

    def has_section(self, a: int, b: int) -> bool:
        return (a, b) in self.sections or (b, a) in self.sections


class TokyoMap:
    DISTRICT_POINTS = {5: 10, 6: 5, 7: 10, 8: 5, 9: 10, 10: 5, 11: 10, 12: 5}
    NUM_STATIONS = 52

    GRID = [
        ['C', 'T', '_', 'C', 'S', 'C', '_', 'P', '_', 'T'],
        ['_', 'S', '_', '_', 'S', '_', 'T', 'T', 'S', 'C'],
        ['P', '_', '_', 'P', 'T', 'P', '_', '_', '_', '_'],
        ['_', 'C', '_', 'C', '_', 'S', '_', 'S', '_', 'P'],
        ['T', '_', '_', '_', '_', 'T', '_', '_', 'C', '_'],
        ['_', 'P', '_', '_', 'P', 'C', '_', 'C', '_', 'T'],
        ['S', '_', 'C', 'T', '_', 'S', 'P', 'S', 'T', 'P'],
        ['P', 'P', '_', 'T', '_', '_', '_', '_', '_', 'S'],
        ['C', 'T', '_', '_', 'S', '_', 'P', 'C', 'T', '_'],
        ['P', '_', '_', 'S', '_', 'C', '_', '_', '_', 'S'],
    ]

    SYMBOL_MAP = {
        'C': Symbol.CIRCLE,
        'T': Symbol.TRIANGLE,
        'S': Symbol.SQUARE,
        'P': Symbol.PENTAGON,
    }

    DEPARTURES = [
        (1, 4, "purple"),
        (7, 1, "blue"),
        (5, 5, "pink"),
        (6, 8, "brown"),
    ]

    CONNECTIONS = {
        (0, 1), (0, 7), (0, 13), (1, 2), (1, 7), (1, 14), (2, 3), (2, 8), (2, 14),
        (3, 4), (3, 8), (3, 17), (4, 5), (4, 8), (4, 9), (4, 16), (5, 6), (5, 9),
        (5, 10), (5, 11), (6, 11), (6, 12), (7, 8), (7, 13), (7, 17), (8, 9),
        (8, 14), (8, 15), (8, 16), (9, 10), (9, 16), (10, 11), (10, 20), (10, 21),
        (11, 12), (11, 24), (12, 20), (12, 21), (13, 14), (13, 17), (13, 22),
        (14, 18), (14, 23), (15, 18), (15, 19), (15, 26), (16, 19), (17, 22),
        (17, 25), (18, 19), (18, 27), (18, 32), (19, 20), (19, 23), (19, 28),
        (19, 31), (20, 21), (20, 24), (20, 27), (21, 24), (21, 29), (22, 25),
        (22, 30), (23, 26), (23, 27), (23, 35), (24, 28), (24, 29), (24, 36),
        (25, 30), (25, 31), (25, 39), (26, 27), (26, 32), (26, 33), (27, 28),
        (27, 33), (27, 34), (28, 29), (28, 34), (28, 36), (29, 36), (29, 37),
        (30, 31), (30, 38), (30, 39), (31, 32), (31, 39), (32, 33), (32, 40),
        (33, 34), (34, 35), (35, 36), (35, 46), (36, 37), (36, 41), (36, 45),
        (36, 47), (37, 41), (37, 46), (38, 39), (38, 42), (39, 40), (39, 43),
        (39, 49), (40, 44), (40, 49), (41, 47), (41, 51), (42, 43), (42, 48),
        (43, 44), (43, 48), (44, 45), (44, 49), (44, 50), (45, 46), (45, 50),
        (46, 47), (47, 51), (48, 49), (49, 50), (50, 51),
        (14, 15), (14, 31), (15, 16), (16, 20), (20, 28), (28, 35), (31, 40), (35, 40),
    }

    CENTRAL_LOOP_EDGES = {
        (14, 15), (14, 31), (15, 16), (16, 20), (20, 28), (28, 35), (31, 40), (35, 40),
    }

    CENTRAL_LOOP_STATIONS = {14, 15, 16, 20, 28, 31, 35, 40}

    CENTRAL_LOOP_VISUAL = [
        (2, 3), (2, 6), (3, 7), (6, 7), (7, 6), (7, 3), (6, 2), (3, 2),
    ]

    CENTRAL_LOOP_VISUAL_SEGMENTS: list[tuple[tuple[int, int], tuple[int, int]]] = []

    NUM_CONNECTIONS = len(CONNECTIONS)

    OUTER_CORNER_TOP_LEFT = {(0, 0)}
    OUTER_CORNER_TOP_RIGHT = {(0, 9)}
    OUTER_CORNER_BOTTOM_RIGHT = {(9, 9)}
    OUTER_CORNER_BOTTOM_LEFT = {(9, 0)}

    OUTER_TOP_LEFT = {
        (0, 1), (0, 2), (0, 3), (0, 4), (1, 0), (1, 1), (1, 2), (2, 0), (2, 1), (3, 0), (4, 0),
    }
    OUTER_TOP_RIGHT = {
        (0, 5), (0, 6), (0, 7), (0, 8), (1, 7), (1, 8), (1, 9), (2, 8), (2, 9), (3, 9), (4, 9),
    }
    OUTER_BOTTOM_RIGHT = {
        (9, 5), (9, 6), (9, 7), (9, 8), (8, 7), (8, 8), (8, 9), (7, 8), (7, 9), (6, 9), (5, 9),
    }
    OUTER_BOTTOM_LEFT = {
        (9, 1), (9, 2), (9, 3), (9, 4), (8, 0), (8, 1), (8, 2), (7, 0), (7, 1), (6, 0), (5, 0),
    }

    INNER_TOP_LEFT = {(1, 3), (1, 4), (2, 2), (2, 3), (2, 4), (3, 1), (3, 2), (4, 1), (4, 2)}
    INNER_TOP_RIGHT = {(1, 5), (1, 6), (2, 5), (2, 6), (2, 7), (3, 7), (3, 8), (4, 7), (4, 8)}
    INNER_BOTTOM_RIGHT = {(8, 5), (8, 6), (7, 5), (7, 6), (7, 7), (6, 7), (6, 8), (5, 7), (5, 8)}
    INNER_BOTTOM_LEFT = {(8, 3), (8, 4), (7, 2), (7, 3), (7, 4), (6, 1), (6, 2), (5, 1), (5, 2)}

    @classmethod
    def _init_loop_segments(cls):
        if not cls.CENTRAL_LOOP_VISUAL_SEGMENTS:
            loop = cls.CENTRAL_LOOP_VISUAL
            for i in range(len(loop)):
                p1 = loop[i]
                p2 = loop[(i + 1) % len(loop)]
                cls.CENTRAL_LOOP_VISUAL_SEGMENTS.append((p1, p2))

    def __init__(self):
        self.stations: dict[int, Station] = {}
        self.connections: set[tuple[int, int]] = set()
        self.central_loop_stations: set[int] = set()
        self._coord_to_id: dict[tuple[int, int], int] = {}
        self._connection_to_idx: dict[tuple[int, int], int] = {}
        self._build_map()
        self._build_connections()
        self._init_loop_segments()

    def _get_district(self, row: int, col: int) -> int:
        coord = (row, col)
        if 3 <= row <= 6 and 3 <= col <= 6:
            return 0
        if coord in self.OUTER_CORNER_TOP_LEFT:
            return 5
        if coord in self.OUTER_CORNER_TOP_RIGHT:
            return 7
        if coord in self.OUTER_CORNER_BOTTOM_RIGHT:
            return 9
        if coord in self.OUTER_CORNER_BOTTOM_LEFT:
            return 11
        if coord in self.OUTER_TOP_LEFT:
            return 6
        if coord in self.OUTER_TOP_RIGHT:
            return 8
        if coord in self.OUTER_BOTTOM_LEFT:
            return 12
        if coord in self.OUTER_BOTTOM_RIGHT:
            return 10
        if coord in self.INNER_TOP_LEFT:
            return 1
        if coord in self.INNER_TOP_RIGHT:
            return 2
        if coord in self.INNER_BOTTOM_RIGHT:
            return 3
        if coord in self.INNER_BOTTOM_LEFT:
            return 4
        return 0

    def _build_map(self):
        station_id = 0
        for row in range(10):
            for col in range(10):
                cell = self.GRID[row][col]
                if cell == '_':
                    continue
                symbol = self.SYMBOL_MAP[cell]
                district = self._get_district(row, col)
                on_loop = station_id in self.CENTRAL_LOOP_STATIONS
                station = Station(
                    id=station_id,
                    row=row,
                    col=col,
                    symbol=symbol,
                    district=district,
                    on_central_loop=on_loop,
                )
                self.stations[station_id] = station
                self._coord_to_id[(row, col)] = station_id
                if on_loop:
                    self.central_loop_stations.add(station_id)
                station_id += 1

        for row, col, color in self.DEPARTURES:
            sid = self._coord_to_id.get((row, col))
            if sid is not None:
                self.stations[sid].is_departure = True
                self.stations[sid].departure_color = color

    def _build_connections(self):
        self.connections = set(self.CONNECTIONS)
        sorted_connections = sorted(self.CONNECTIONS)
        self._connection_to_idx = {conn: i for i, conn in enumerate(sorted_connections)}

    def can_connect(self, from_id: int, to_id: int) -> bool:
        key = (min(from_id, to_id), max(from_id, to_id))
        return key in self.connections

    def is_central_loop_edge(self, from_id: int, to_id: int) -> bool:
        key = (min(from_id, to_id), max(from_id, to_id))
        return key in self.CENTRAL_LOOP_EDGES

    def get_adjacent(self, station_id: int) -> list[int]:
        adjacent = []
        for a, b in self.connections:
            if a == station_id:
                adjacent.append(b)
            elif b == station_id:
                adjacent.append(a)
        return adjacent

    def print_grid(self):
        print("\nStation Grid (ID at each position, _ = empty):")
        for row in range(10):
            line = ""
            for col in range(10):
                sid = self._coord_to_id.get((row, col))
                line += f"{sid:2d} " if sid is not None else " _ "
            print(line)
        print(f"\nTotal stations: {len(self.stations)}")
        print(f"Total connections: {len(self.connections)}")


class GameState:
    LINE_COLORS = ["purple", "blue", "pink", "brown"]

    DECK_COMPOSITION = [
        Card(CardType.SYMBOL, Symbol.TRIANGLE, False),
        Card(CardType.SYMBOL, Symbol.CIRCLE, True),
        Card(CardType.SYMBOL, Symbol.SQUARE, True),
        Card(CardType.SYMBOL, Symbol.PENTAGON, False),
        Card(CardType.SYMBOL, Symbol.SQUARE, False),
        Card(CardType.SYMBOL, Symbol.CIRCLE, False),
        Card(CardType.SYMBOL, Symbol.PENTAGON, True),
        Card(CardType.JOKER, None, False),
        Card(CardType.JOKER, None, True),
        Card(CardType.SPLIT, None, True),
        Card(CardType.SYMBOL, Symbol.TRIANGLE, True),
    ]

    def __init__(self, tokyo_map: TokyoMap, active_objectives: Optional[list[SharedObjective]] = None):
        self.map = tokyo_map
        self.lines: dict[str, SubwayLine] = {c: SubwayLine(c) for c in self.LINE_COLORS}
        self.all_sections: set[tuple[int, int]] = set()
        self.double_sections: set[tuple[int, int]] = set()
        self.tourist_stamps: set[int] = set()
        self.current_round = 0
        self.current_line: Optional[SubwayLine] = None
        self.subway_count = 0
        self.turn_in_round = 0
        self.split_mode = False
        self.active_objectives: list[SharedObjective] = active_objectives or []

    def start_round(self, round_num: int):
        self.current_round = round_num
        color = self.LINE_COLORS[round_num]
        self.current_line = self.lines[color]
        self.subway_count = 0
        self.turn_in_round = 0
        self.split_mode = False

        for sid, station in self.map.stations.items():
            if station.is_departure and station.departure_color == color:
                if sid not in self.current_line.stations:
                    self.current_line.stations.append(sid)
                break

    def get_valid_moves(self, card: Card) -> list[tuple[int, int, bool]]:
        if not self.current_line or not self.current_line.stations:
            return []
        if card.card_type == CardType.SPLIT:
            return []

        valid = []
        target_symbols = card.get_valid_symbols()
        is_joker = card.card_type == CardType.JOKER

        if self.split_mode:
            start_points = list(self.current_line.stations)
        else:
            start_points = self.current_line.get_endpoints()

        for from_id in start_points:
            for to_id, to_station in self.map.stations.items():
                if to_station.symbol not in target_symbols:
                    continue
                if not self.map.can_connect(from_id, to_id):
                    continue

                key = (min(from_id, to_id), max(from_id, to_id))
                is_green_edge = self.map.is_central_loop_edge(from_id, to_id)
                already_used = key in self.all_sections or is_green_edge

                if already_used and not is_joker:
                    continue
                if already_used and key in self.double_sections:
                    continue
                if already_used and self.current_line.has_section(from_id, to_id):
                    continue
                if to_id in self.current_line.stations:
                    continue
                if self._would_cross_existing(from_id, to_id):
                    continue

                valid.append((from_id, to_id, already_used))

        return valid

    def _would_cross_existing(self, from_id: int, to_id: int) -> bool:
        f = self.map.stations[from_id]
        t = self.map.stations[to_id]

        for a, b in self.all_sections:
            sa = self.map.stations[a]
            sb = self.map.stations[b]
            if from_id in (a, b) or to_id in (a, b):
                continue
            if self._segments_cross(f.row, f.col, t.row, t.col, sa.row, sa.col, sb.row, sb.col):
                return True

        for (r1, c1), (r2, c2) in self.map.CENTRAL_LOOP_VISUAL_SEGMENTS:
            if (f.row, f.col) in ((r1, c1), (r2, c2)) or (t.row, t.col) in ((r1, c1), (r2, c2)):
                continue
            if self._segments_cross(f.row, f.col, t.row, t.col, r1, c1, r2, c2):
                return True

        return False

    def _segments_cross(self, r1, c1, r2, c2, r3, c3, r4, c4) -> bool:
        def ccw(ax, ay, bx, by, cx, cy):
            return (cy - ay) * (bx - ax) > (by - ay) * (cx - ax)

        if ccw(r1, c1, r3, c3, r4, c4) != ccw(r2, c2, r3, c3, r4, c4) and \
           ccw(r1, c1, r2, c2, r3, c3) != ccw(r1, c1, r2, c2, r4, c4):
            return True
        return False

    def make_move(self, from_id: int, to_id: int, is_double: bool):
        key = (min(from_id, to_id), max(from_id, to_id))

        if self.split_mode:
            self.split_mode = False

        self.current_line.add_section(from_id, to_id)

        if is_double:
            self.double_sections.add(key)
        else:
            self.all_sections.add(key)

        self._check_interchange(to_id)

    def clear_split_mode(self):
        self.split_mode = False

    def _check_interchange(self, station_id: int):
        line_count = sum(1 for line in self.lines.values() if station_id in line.stations)
        if station_id in self.map.central_loop_stations:
            line_count += 1
        if line_count >= 2:
            district = self.map.stations[station_id].district
            if district >= 5:
                self.tourist_stamps.add(district)

    def calculate_line_score(self, line: SubwayLine) -> int:
        if not line.stations:
            return 0
        district_counts = {}
        for sid in line.stations:
            d = self.map.stations[sid].district
            district_counts[d] = district_counts.get(d, 0) + 1
        num_districts = len(district_counts)
        max_in_district = max(district_counts.values())
        return num_districts * max_in_district

    def check_objective(self, objective: SharedObjective) -> bool:
        if objective == SharedObjective.TOURIST_STAMPS_4:
            return len(self.tourist_stamps) >= 4
        elif objective == SharedObjective.INTERCHANGE_4_LINES:
            for sid in self.map.stations:
                count = sum(1 for line in self.lines.values() if sid in line.stations)
                if sid in self.map.central_loop_stations:
                    count += 1
                if count >= 4:
                    return True
            return False
        elif objective == SharedObjective.ALL_LOOP_STATIONS:
            for sid in self.map.central_loop_stations:
                if not any(sid in line.stations for line in self.lines.values()):
                    return False
            return True
        elif objective == SharedObjective.ALL_13_DISTRICTS:
            covered_districts = set()
            for line in self.lines.values():
                for sid in line.stations:
                    covered_districts.add(self.map.stations[sid].district)
            return len(covered_districts) >= 13
        elif objective == SharedObjective.ALL_CENTRAL_STATIONS:
            central_stations = {sid for sid, st in self.map.stations.items() if st.district == 0}
            for sid in central_stations:
                if not any(sid in line.stations for line in self.lines.values()):
                    return False
            return True
        return False

    def get_completed_objectives(self) -> list[SharedObjective]:
        return [obj for obj in self.active_objectives if self.check_objective(obj)]

    def calculate_final_score(self) -> dict:
        scores = {
            "line_scores": {},
            "total_lines": 0,
            "tourist_stamps": 0,
            "loop_penalty": 0,
            "interchange_bonus": 0,
            "objectives_completed": [],
            "objectives_bonus": 0,
            "final": 0,
        }

        for color, line in self.lines.items():
            s = self.calculate_line_score(line)
            scores["line_scores"][color] = s
            scores["total_lines"] += s

        for d in self.tourist_stamps:
            scores["tourist_stamps"] += self.map.DISTRICT_POINTS.get(d, 0)

        connected = set()
        for line in self.lines.values():
            for sid in line.stations:
                if sid in self.map.central_loop_stations:
                    connected.add(sid)
        scores["loop_penalty"] = (len(self.map.central_loop_stations) - len(connected)) * 3

        for sid in self.map.stations:
            count = sum(1 for line in self.lines.values() if sid in line.stations)
            if sid in self.map.central_loop_stations:
                count += 1
            if count == 3:
                scores["interchange_bonus"] += 5
            elif count == 4:
                scores["interchange_bonus"] += 15
            elif count >= 5:
                scores["interchange_bonus"] += 30

        scores["objectives_completed"] = [obj.name for obj in self.get_completed_objectives()]
        scores["objectives_bonus"] = len(scores["objectives_completed"]) * 10

        scores["final"] = (
            scores["total_lines"]
            + scores["tourist_stamps"]
            - scores["loop_penalty"]
            + scores["interchange_bonus"]
            + scores["objectives_bonus"]
        )
        return scores
