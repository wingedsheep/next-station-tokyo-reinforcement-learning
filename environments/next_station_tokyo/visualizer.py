"""
Next Station: Tokyo - Game Visualizer
"""

from typing import Optional

import matplotlib.pyplot as plt

from .game import Card, CardType, GameState, Symbol, TokyoMap


class GameVisualizer:
    COLORS = {
        "purple": "#9B59B6",
        "blue": "#3498DB",
        "pink": "#E91E63",
        "brown": "#8D6E63",
        "green": "#27AE60",
    }
    SYMBOL_MARKERS = {
        Symbol.CIRCLE: 'o',
        Symbol.TRIANGLE: '^',
        Symbol.SQUARE: 's',
        Symbol.PENTAGON: 'p',
    }

    def __init__(self, tokyo_map: TokyoMap):
        self.map = tokyo_map

    def draw(
        self,
        state: GameState,
        title: str = "",
        save_path: Optional[str] = None,
        current_card: Optional[Card] = None,
    ):
        fig, ax = plt.subplots(figsize=(14, 12))
        ax.set_xlim(-1, 12)
        ax.set_ylim(-0.5, 9.5)
        ax.set_aspect('equal')
        ax.invert_yaxis()
        ax.set_facecolor('#FAFAFA')
        ax.axis('off')

        self._draw_districts(ax)
        self._draw_central_loop(ax)

        for a, b in self.map.connections:
            sa, sb = self.map.stations[a], self.map.stations[b]
            ax.plot(
                [sa.col, sb.col], [sa.row, sb.row],
                color='#E0E0E0', linewidth=0.5, zorder=1,
            )

        for color, line in state.lines.items():
            for from_id, to_id in line.sections:
                s1, s2 = self.map.stations[from_id], self.map.stations[to_id]
                key = (min(from_id, to_id), max(from_id, to_id))
                lw = 5 if key in state.double_sections else 3
                ax.plot(
                    [s1.col, s2.col], [s1.row, s2.row],
                    color=self.COLORS[color], linewidth=lw, zorder=5,
                )

        for sid, station in self.map.stations.items():
            colors_on = [c for c, l in state.lines.items() if sid in l.stations]
            fill = self.COLORS[colors_on[0]] if colors_on else 'white'
            edge = self.COLORS.get(station.departure_color, '#333') if station.is_departure else '#333'
            marker = self.SYMBOL_MARKERS[station.symbol]
            ax.scatter(
                station.col, station.row, marker=marker, s=200,
                c=fill, edgecolors=edge, linewidths=2, zorder=10,
            )
            ax.annotate(
                str(sid), (station.col, station.row), fontsize=6,
                ha='center', va='center', color='gray', zorder=11,
            )

        scores = state.calculate_final_score()
        info = f"Round: {state.current_round + 1}/4\n"
        info += f"Subway: {state.subway_count}/5\n"
        info += f"Turn: {state.turn_in_round}\n\n"

        if current_card:
            card_str = ""
            if current_card.is_pink:
                card_str += "PINK "
            if current_card.card_type == CardType.JOKER:
                card_str += "JOKER"
            elif current_card.card_type == CardType.SPLIT:
                card_str += "SPLIT"
            elif current_card.symbol:
                card_str += current_card.symbol.name
            info += f"Card: {card_str}\n"
        else:
            info += "Card: None\n"

        if state.split_mode:
            info += ">> SPLIT ACTIVE <<\n"

        info += "\n"
        info += f"Lines: {scores['total_lines']}\n"
        info += f"Stamps: +{scores['tourist_stamps']}\n"
        info += f"Loop: -{scores['loop_penalty']}\n"
        info += f"Interchange: +{scores['interchange_bonus']}\n"

        if state.active_objectives:
            completed = state.get_completed_objectives()
            info += f"Objectives: {len(completed)}/{len(state.active_objectives)} (+{len(completed)*10})\n"

        info += "─────────\n"
        info += f"TOTAL: {scores['final']}"

        ax.text(
            10.5, 4.5, info, fontsize=11, verticalalignment='center',
            fontfamily='monospace', bbox=dict(boxstyle='round', facecolor='white', alpha=0.9),
        )
        ax.set_title(title, fontsize=12, fontweight='bold')

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
            plt.close()
        else:
            plt.tight_layout()
            return fig, ax

    def _draw_districts(self, ax):
        yellow = '#FFD700'
        lw = 2.5

        def get_district(row, col):
            if row < 0 or row > 9 or col < 0 or col > 9:
                return -1
            return self.map._get_district(row, col)

        edges = set()
        for row in range(10):
            for col in range(10):
                d = get_district(row, col)
                if get_district(row - 1, col) != d:
                    edges.add(((col - 0.5, row - 0.5), (col + 0.5, row - 0.5)))
                if get_district(row + 1, col) != d:
                    edges.add(((col - 0.5, row + 0.5), (col + 0.5, row + 0.5)))
                if get_district(row, col - 1) != d:
                    edges.add(((col - 0.5, row - 0.5), (col - 0.5, row + 0.5)))
                if get_district(row, col + 1) != d:
                    edges.add(((col + 0.5, row - 0.5), (col + 0.5, row + 0.5)))

        for (x1, y1), (x2, y2) in edges:
            ax.plot([x1, x2], [y1, y2], color=yellow, linewidth=lw)

    def _draw_central_loop(self, ax):
        coords = [(col, row) for row, col in self.map.CENTRAL_LOOP_VISUAL]
        coords.append(coords[0])
        xs, ys = zip(*coords)
        ax.plot(xs, ys, color=self.COLORS['green'], linewidth=5, alpha=0.7, zorder=2)
