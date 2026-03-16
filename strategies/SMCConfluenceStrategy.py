"""
SMC Confluence Strategy - Bidirectional Futures Strategy using Smart Money Concepts.

Uses all 5 SMC indicators (FVG, Swing H/L, BOS/CHoCH, Order Blocks, Liquidity)
with a confluence-based scoring system for long and short entries on the 1h timeframe.
Extensively parameterized for Freqtrade hyperopt optimization.
"""

import numpy as np
import pandas as pd
from pandas import DataFrame
from typing import Optional
from datetime import datetime

from freqtrade.strategy import (
    IStrategy,
    IntParameter,
    DecimalParameter,
    BooleanParameter,
    CategoricalParameter,
)
from smartmoneyconcepts.smc import smc


class SMCConfluenceStrategy(IStrategy):
    INTERFACE_VERSION = 3

    can_short = True
    timeframe = "1h"

    # Must exceed max swing_length (100) * 2 (internal doubling) + buffer
    startup_candle_count = 210

    stoploss = -0.05
    minimal_roi = {"0": 0.10}

    # ──────────────────────────────────────────────
    # Hyperparameters — SMC Indicator Configuration
    # ──────────────────────────────────────────────

    swing_length = IntParameter(10, 100, default=50, space="buy", optimize=True)
    liq_range_percent = DecimalParameter(
        0.005, 0.050, default=0.010, decimals=3, space="buy", optimize=True
    )
    close_break = BooleanParameter(default=True, space="buy", optimize=True)
    close_mitigation = BooleanParameter(default=False, space="buy", optimize=True)

    # ──────────────────────────────────────────────
    # Hyperparameters — Entry Confluence
    # ──────────────────────────────────────────────

    structure_type = CategoricalParameter(
        ["bos_only", "choch_only", "bos_or_choch"],
        default="bos_or_choch",
        space="buy",
        optimize=True,
    )
    min_confluence_long = IntParameter(2, 4, default=3, space="buy", optimize=True)
    min_confluence_short = IntParameter(2, 4, default=3, space="sell", optimize=True)

    # How close price must be to an OB zone (as fraction of price)
    ob_proximity_pct = DecimalParameter(
        0.001, 0.020, default=0.005, decimals=3, space="buy", optimize=True
    )
    # Minimum OB strength (Percentage column) to consider
    ob_min_percentage = DecimalParameter(
        0.0, 50.0, default=10.0, decimals=1, space="buy", optimize=True
    )
    # Max candles since FVG formation to still consider it active
    fvg_max_age = IntParameter(5, 100, default=50, space="buy", optimize=True)
    # Max candles since OB formation to still consider it active
    ob_max_age = IntParameter(5, 200, default=100, space="buy", optimize=True)
    # Max candles since BOS/CHoCH broken index to consider signal still active
    structure_max_age = IntParameter(3, 50, default=20, space="buy", optimize=True)
    # Whether liquidity sweep is a hard requirement vs optional confluence
    require_liquidity_sweep = BooleanParameter(default=False, space="buy", optimize=True)
    # Max candles since liquidity sweep to consider it recent
    liq_sweep_max_age = IntParameter(3, 50, default=15, space="buy", optimize=True)

    # ──────────────────────────────────────────────
    # Hyperparameters — Exit Configuration
    # ──────────────────────────────────────────────

    exit_on_opposing_structure = BooleanParameter(
        default=True, space="sell", optimize=True
    )
    exit_on_fvg_mitigation = BooleanParameter(
        default=False, space="sell", optimize=True
    )
    exit_on_liquidity_target = BooleanParameter(
        default=True, space="sell", optimize=True
    )

    # ──────────────────────────────────────────────
    # Hyperparameters — Risk / Leverage
    # ──────────────────────────────────────────────

    leverage_value = DecimalParameter(
        1.0, 5.0, default=2.0, decimals=1, space="buy", optimize=True
    )

    # ──────────────────────────────────────────────
    # populate_indicators
    # ──────────────────────────────────────────────

    def populate_indicators(
        self, dataframe: DataFrame, metadata: dict
    ) -> DataFrame:
        ohlc = dataframe[["open", "high", "low", "close", "volume"]].copy()

        # --- Compute raw SMC indicators ---
        swing_hl = smc.swing_highs_lows(ohlc, swing_length=self.swing_length.value)
        bos_choch_data = smc.bos_choch(
            ohlc, swing_hl, close_break=self.close_break.value
        )
        ob_data = smc.ob(
            ohlc, swing_hl, close_mitigation=self.close_mitigation.value
        )
        fvg_data = smc.fvg(ohlc)
        # liquidity() mutates swing_highs_lows — pass a copy
        liq_data = smc.liquidity(
            ohlc, swing_hl.copy(), range_percent=self.liq_range_percent.value
        )

        # --- Store raw columns with prefixes ---
        for col in ["FVG", "Top", "Bottom", "MitigatedIndex"]:
            dataframe[f"fvg_{col}"] = fvg_data[col].values
        for col in ["HighLow", "Level"]:
            dataframe[f"swing_{col}"] = swing_hl[col].values
        for col in ["BOS", "CHOCH", "Level", "BrokenIndex"]:
            dataframe[f"struct_{col}"] = bos_choch_data[col].values
        for col in ["OB", "Top", "Bottom", "OBVolume", "MitigatedIndex", "Percentage"]:
            dataframe[f"ob_{col}"] = ob_data[col].values
        for col in ["Liquidity", "Level", "End", "Swept"]:
            dataframe[f"liq_{col}"] = liq_data[col].values

        # --- Compute derived signals ---
        self._compute_active_zones(dataframe)
        self._compute_structure_signals(dataframe)
        self._compute_liquidity_signals(dataframe)

        return dataframe

    def _compute_active_zones(self, dataframe: DataFrame) -> None:
        """
        Single forward pass to track active (unmitigated, unexpired) OBs and FVGs
        and check if current price is near them.
        """
        n = len(dataframe)
        ob_max_age_val = self.ob_max_age.value
        fvg_max_age_val = self.fvg_max_age.value
        ob_proximity_val = self.ob_proximity_pct.value
        ob_min_pct_val = self.ob_min_percentage.value

        ob_bull_active = np.zeros(n, dtype=np.int8)
        ob_bear_active = np.zeros(n, dtype=np.int8)
        fvg_bull_active = np.zeros(n, dtype=np.int8)
        fvg_bear_active = np.zeros(n, dtype=np.int8)
        fvg_bull_mitigated_now = np.zeros(n, dtype=np.int8)
        fvg_bear_mitigated_now = np.zeros(n, dtype=np.int8)

        # Active zone lists: (index, top, bottom, [percentage], mitigated_index)
        active_bull_obs = []
        active_bear_obs = []
        active_bull_fvgs = []
        active_bear_fvgs = []

        close_arr = dataframe["close"].values
        ob_OB = dataframe["ob_OB"].values
        ob_Top = dataframe["ob_Top"].values
        ob_Bottom = dataframe["ob_Bottom"].values
        ob_Pct = dataframe["ob_Percentage"].values
        ob_Mit = dataframe["ob_MitigatedIndex"].values
        fvg_FVG = dataframe["fvg_FVG"].values
        fvg_Top = dataframe["fvg_Top"].values
        fvg_Bottom = dataframe["fvg_Bottom"].values
        fvg_Mit = dataframe["fvg_MitigatedIndex"].values

        for i in range(n):
            close_price = close_arr[i]

            # --- Register new OBs ---
            if ob_OB[i] == 1:
                active_bull_obs.append(
                    (i, ob_Top[i], ob_Bottom[i], ob_Pct[i], ob_Mit[i])
                )
            elif ob_OB[i] == -1:
                active_bear_obs.append(
                    (i, ob_Top[i], ob_Bottom[i], ob_Pct[i], ob_Mit[i])
                )

            # --- Register new FVGs ---
            if fvg_FVG[i] == 1:
                active_bull_fvgs.append(
                    (i, fvg_Top[i], fvg_Bottom[i], fvg_Mit[i])
                )
            elif fvg_FVG[i] == -1:
                active_bear_fvgs.append(
                    (i, fvg_Top[i], fvg_Bottom[i], fvg_Mit[i])
                )

            # --- Prune expired/mitigated OBs ---
            # MitigatedIndex == 0 means "not yet mitigated"
            active_bull_obs = [
                ob
                for ob in active_bull_obs
                if (i - ob[0]) <= ob_max_age_val
                and (ob[4] == 0 or ob[4] > i)
            ]
            active_bear_obs = [
                ob
                for ob in active_bear_obs
                if (i - ob[0]) <= ob_max_age_val
                and (ob[4] == 0 or ob[4] > i)
            ]

            # --- Prune expired/mitigated FVGs ---
            active_bull_fvgs = [
                fvg
                for fvg in active_bull_fvgs
                if (i - fvg[0]) <= fvg_max_age_val
                and (fvg[3] == 0 or fvg[3] > i)
            ]
            active_bear_fvgs = [
                fvg
                for fvg in active_bear_fvgs
                if (i - fvg[0]) <= fvg_max_age_val
                and (fvg[3] == 0 or fvg[3] > i)
            ]

            # --- Check if price is near any active bullish OB ---
            proximity = close_price * ob_proximity_val
            for ob in active_bull_obs:
                if ob[3] >= ob_min_pct_val:
                    if (ob[2] - proximity) <= close_price <= (ob[1] + proximity):
                        ob_bull_active[i] = 1
                        break

            # --- Check if price is near any active bearish OB ---
            for ob in active_bear_obs:
                if ob[3] >= ob_min_pct_val:
                    if (ob[2] - proximity) <= close_price <= (ob[1] + proximity):
                        ob_bear_active[i] = 1
                        break

            # --- Check if price is near any active bullish FVG ---
            for fvg in active_bull_fvgs:
                if (fvg[2] - proximity) <= close_price <= (fvg[1] + proximity):
                    fvg_bull_active[i] = 1
                    break

            # --- Check if price is near any active bearish FVG ---
            for fvg in active_bear_fvgs:
                if (fvg[2] - proximity) <= close_price <= (fvg[1] + proximity):
                    fvg_bear_active[i] = 1
                    break

            # --- Detect FVG mitigation events at this candle ---
            # Check all originally tracked bull FVGs whose MitigatedIndex == i
            if fvg_Mit[i] != 0 and not np.isnan(fvg_Mit[i]):
                pass  # This row has a FVG; its mitigation is at fvg_Mit[i]

            # Scan the raw data for any FVG whose MitigatedIndex == current row
            # We do this efficiently using the active lists
            for fvg in list(active_bull_fvgs):
                if fvg[3] == i:
                    fvg_bull_mitigated_now[i] = 1
                    break
            for fvg in list(active_bear_fvgs):
                if fvg[3] == i:
                    fvg_bear_mitigated_now[i] = 1
                    break

        dataframe["ob_bull_active"] = ob_bull_active
        dataframe["ob_bear_active"] = ob_bear_active
        dataframe["fvg_bull_active"] = fvg_bull_active
        dataframe["fvg_bear_active"] = fvg_bear_active
        dataframe["fvg_bull_mitigated_now"] = fvg_bull_mitigated_now
        dataframe["fvg_bear_mitigated_now"] = fvg_bear_mitigated_now

    def _compute_structure_signals(self, dataframe: DataFrame) -> None:
        """
        Remap BOS/CHoCH signals to BrokenIndex position, then compute
        rolling 'recent structure break' signals.
        """
        n = len(dataframe)
        struct_type = self.structure_type.value
        max_age = self.structure_max_age.value

        struct_bull_events = np.zeros(n, dtype=np.int8)
        struct_bear_events = np.zeros(n, dtype=np.int8)

        bos_arr = dataframe["struct_BOS"].values
        choch_arr = dataframe["struct_CHOCH"].values
        broken_arr = dataframe["struct_BrokenIndex"].values

        for i in range(n):
            broken_idx = broken_arr[i]
            if np.isnan(broken_idx):
                continue
            broken_idx = int(broken_idx)
            if broken_idx >= n:
                continue

            bos_val = bos_arr[i]
            choch_val = choch_arr[i]

            # Determine if this is a bullish or bearish event based on structure_type
            is_bull = False
            is_bear = False

            if struct_type == "bos_only":
                is_bull = bos_val == 1
                is_bear = bos_val == -1
            elif struct_type == "choch_only":
                is_bull = choch_val == 1
                is_bear = choch_val == -1
            else:  # bos_or_choch
                is_bull = (bos_val == 1) or (choch_val == 1)
                is_bear = (bos_val == -1) or (choch_val == -1)

            if is_bull:
                struct_bull_events[broken_idx] = 1
            if is_bear:
                struct_bear_events[broken_idx] = 1

        # Rolling max to detect "any event in last N candles"
        dataframe["struct_bull_recent"] = (
            pd.Series(struct_bull_events)
            .rolling(max_age, min_periods=1)
            .max()
            .values.astype(np.int8)
        )
        dataframe["struct_bear_recent"] = (
            pd.Series(struct_bear_events)
            .rolling(max_age, min_periods=1)
            .max()
            .values.astype(np.int8)
        )

    def _compute_liquidity_signals(self, dataframe: DataFrame) -> None:
        """
        Remap liquidity sweep events to the Swept index, then compute
        rolling 'recent liquidity sweep' signals.

        Bearish liquidity (lows) swept → bullish signal (stop hunt below completed)
        Bullish liquidity (highs) swept → bearish signal (stop hunt above completed)
        """
        n = len(dataframe)
        max_age = self.liq_sweep_max_age.value

        liq_swept_below_events = np.zeros(n, dtype=np.int8)
        liq_swept_above_events = np.zeros(n, dtype=np.int8)

        liq_arr = dataframe["liq_Liquidity"].values
        swept_arr = dataframe["liq_Swept"].values

        for i in range(n):
            liq_val = liq_arr[i]
            swept_val = swept_arr[i]

            if np.isnan(liq_val) or np.isnan(swept_val):
                continue
            swept_idx = int(swept_val)
            if swept_idx <= 0 or swept_idx >= n:
                continue

            if liq_val == -1:
                # Bearish liquidity (lows) swept → bullish setup signal
                liq_swept_below_events[swept_idx] = 1
            elif liq_val == 1:
                # Bullish liquidity (highs) swept → bearish setup signal
                liq_swept_above_events[swept_idx] = 1

        dataframe["liq_swept_below_recent"] = (
            pd.Series(liq_swept_below_events)
            .rolling(max_age, min_periods=1)
            .max()
            .values.astype(np.int8)
        )
        dataframe["liq_swept_above_recent"] = (
            pd.Series(liq_swept_above_events)
            .rolling(max_age, min_periods=1)
            .max()
            .values.astype(np.int8)
        )

    # ──────────────────────────────────────────────
    # populate_entry_trend
    # ──────────────────────────────────────────────

    def populate_entry_trend(
        self, dataframe: DataFrame, metadata: dict
    ) -> DataFrame:
        # === LONG CONFLUENCE SCORE ===
        long_score = (
            dataframe["struct_bull_recent"].astype(int)
            + dataframe["ob_bull_active"].astype(int)
            + dataframe["fvg_bull_active"].astype(int)
            + dataframe["liq_swept_below_recent"].astype(int)
        )

        long_condition = long_score >= self.min_confluence_long.value

        if self.require_liquidity_sweep.value:
            long_condition = long_condition & (
                dataframe["liq_swept_below_recent"] == 1
            )

        dataframe.loc[long_condition, "enter_long"] = 1

        # === SHORT CONFLUENCE SCORE ===
        short_score = (
            dataframe["struct_bear_recent"].astype(int)
            + dataframe["ob_bear_active"].astype(int)
            + dataframe["fvg_bear_active"].astype(int)
            + dataframe["liq_swept_above_recent"].astype(int)
        )

        short_condition = short_score >= self.min_confluence_short.value

        if self.require_liquidity_sweep.value:
            short_condition = short_condition & (
                dataframe["liq_swept_above_recent"] == 1
            )

        dataframe.loc[short_condition, "enter_short"] = 1

        return dataframe

    # ──────────────────────────────────────────────
    # populate_exit_trend
    # ──────────────────────────────────────────────

    def populate_exit_trend(
        self, dataframe: DataFrame, metadata: dict
    ) -> DataFrame:
        exit_long_cond = pd.Series(False, index=dataframe.index)
        exit_short_cond = pd.Series(False, index=dataframe.index)

        # Exit on opposing structure break
        if self.exit_on_opposing_structure.value:
            exit_long_cond = exit_long_cond | (
                dataframe["struct_bear_recent"] == 1
            )
            exit_short_cond = exit_short_cond | (
                dataframe["struct_bull_recent"] == 1
            )

        # Exit when supporting FVG gets mitigated (momentum exhausted)
        if self.exit_on_fvg_mitigation.value:
            exit_long_cond = exit_long_cond | (
                dataframe["fvg_bull_mitigated_now"] == 1
            )
            exit_short_cond = exit_short_cond | (
                dataframe["fvg_bear_mitigated_now"] == 1
            )

        # Exit when opposing liquidity gets swept (profit target zone)
        if self.exit_on_liquidity_target.value:
            exit_long_cond = exit_long_cond | (
                dataframe["liq_swept_above_recent"] == 1
            )
            exit_short_cond = exit_short_cond | (
                dataframe["liq_swept_below_recent"] == 1
            )

        dataframe.loc[exit_long_cond, "exit_long"] = 1
        dataframe.loc[exit_short_cond, "exit_short"] = 1

        return dataframe

    # ──────────────────────────────────────────────
    # Leverage callback
    # ──────────────────────────────────────────────

    def leverage(
        self,
        pair: str,
        current_time: datetime,
        current_rate: float,
        proposed_leverage: float,
        max_leverage: float,
        entry_tag: Optional[str],
        side: str,
        **kwargs,
    ) -> float:
        return min(self.leverage_value.value, max_leverage)
