#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MIT
"""
Regression tests for vertical cross-sections on regional meshes and related fixes.

A synthetic regional mesh (regular 0.05 degree cell centres, 100-102 E, 0-2 N) carries a 2 km
Gaussian mountain and terrain-following levels (zgrid). The tests check that path points beyond the
mesh are blank instead of copying the nearest edge cell, that the single-profile height axis reads
a time-invariant zgrid and uses the domain mean rather than cell 0, that batch plots do not freeze
the time-0 pressure levels, that the path-neighbour cache evicts least-recently-used entries, and
that unit conversion starts from the units the file declares.
"""

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from unittest.mock import MagicMock

import mpasdiag.visualization.cross_section as cross_section_module
from mpasdiag import MPAS3DProcessor, MPASVerticalCrossSectionPlotter

N_LEV = 10
Z_TOP = 20000.0


@pytest.fixture
def regional_case(tmp_path):
    """Synthetic regional mesh with a mountain; the grid file also holds zgrid."""
    lon = np.arange(100.0, 102.0001, 0.05)
    lat = np.arange(0.0, 2.0001, 0.05)
    lon2d, lat2d = np.meshgrid(lon, lat)
    lon_c, lat_c = lon2d.ravel(), lat2d.ravel()
    ter = 2000.0 * np.exp(-((lon_c - 101.0) ** 2 + (lat_c - 1.0) ** 2) / (2 * 0.2**2))
    eta = np.linspace(0.0, 1.0, N_LEV + 1)
    zgrid = ter[:, None] + (Z_TOP - ter[:, None]) * eta[None, :]
    z_mid = 0.5 * (zgrid[:, :-1] + zgrid[:, 1:])
    p_mid = 1.0e5 * np.exp(-z_mid / 8000.0)

    grid_file = tmp_path / "regional.grid.nc"
    xr.Dataset(
        {
            "lonCell": ("nCells", np.radians(lon_c)),
            "latCell": ("nCells", np.radians(lat_c)),
            "zgrid": (("nCells", "nVertLevelsP1"), zgrid),
        }
    ).to_netcdf(grid_file)

    ds = xr.Dataset(
        {
            "theta": (("Time", "nCells", "nVertLevels"), (300.0 + 0.004 * z_mid)[None]),
            "pressure_p": (
                ("Time", "nCells", "nVertLevels"),
                np.zeros_like(p_mid)[None],
            ),
            "pressure_base": (("Time", "nCells", "nVertLevels"), p_mid[None]),
        },
        coords={"Time": pd.date_range("2025-01-01", periods=1)},
    )
    proc = MPAS3DProcessor(str(grid_file), verbose=False)
    proc.dataset = ds
    return {
        "proc": proc,
        "grid_file": str(grid_file),
        "lon": lon_c,
        "lat": lat_c,
        "zgrid": zgrid,
        "z_mid": z_mid,
    }


class TestOffMesh:
    def test_points_beyond_regional_mesh_are_nan(self, regional_case) -> None:
        plotter = MPASVerticalCrossSectionPlotter()
        data = plotter._generate_cross_section_data(
            regional_case["proc"], "theta", (99.0, 1.0), (103.0, 1.0), 0, "modlev", 81
        )
        lons = data["path_lons"]
        values = data["data_values"]
        assert np.all(np.isnan(values[:, lons < 99.89]))
        assert np.all(np.isnan(values[:, lons > 102.11]))
        assert np.all(np.isfinite(values[:, (lons >= 100.0) & (lons <= 102.0)]))

    def test_mask_is_empty_inside_the_mesh(self, regional_case) -> None:
        plotter = MPASVerticalCrossSectionPlotter()
        path_lons = np.linspace(100.2, 101.8, 33)
        path_lats = np.full_like(path_lons, 1.02)
        neighbors = plotter._precompute_path_indices(
            regional_case["lon"], regional_case["lat"], path_lons, path_lats
        )
        mask = plotter._offmesh_mask(
            regional_case["lon"], regional_case["lat"], path_lons, path_lats, neighbors
        )
        assert not mask.any()

    def test_mask_without_neighbours_is_empty(self) -> None:
        mask = MPASVerticalCrossSectionPlotter._offmesh_mask(
            np.zeros(3), np.zeros(3), np.zeros(4), np.zeros(4), None
        )
        assert mask.shape == (4,) and not mask.any()


class TestSingleProfileHeight:
    def test_time_invariant_zgrid_in_dataset(self, regional_case) -> None:
        proc = regional_case["proc"]
        proc.dataset["zgrid"] = (("nCells", "nVertLevelsP1"), regional_case["zgrid"])
        profile = MPASVerticalCrossSectionPlotter()._extract_height_from_dataset(
            proc, 0, np.arange(N_LEV), "zgrid"
        )
        assert profile is not None and profile.shape == (N_LEV,)
        np.testing.assert_allclose(profile, regional_case["z_mid"].mean(axis=0))

    def test_grid_file_profile_is_domain_mean_not_cell_zero(
        self, regional_case
    ) -> None:
        profile = MPASVerticalCrossSectionPlotter._load_height_var_from_grid_file(
            regional_case["grid_file"], "zgrid"
        )
        np.testing.assert_allclose(profile, regional_case["zgrid"].mean(axis=0))
        assert not np.allclose(profile, regional_case["zgrid"][0])


class TestBatchLevels:
    def _run(self, tmp_path, vertical_coord):
        plotter = MPASVerticalCrossSectionPlotter()
        proc = MagicMock(spec=MPAS3DProcessor)
        proc.dataset = xr.Dataset(
            {"theta": (("Time", "nCells", "nVertLevels"), np.ones((2, 4, 3)))},
            coords={"Time": pd.date_range("2025-01-01", periods=2, freq="h")},
        )
        calls = []
        plotter._process_batch_time_step = lambda *a, **k: calls.append(k) or []
        plotter._resolve_vertical_levels = lambda *a, **k: (np.arange(3), "modlev")
        plotter.create_batch_cross_section_plots(
            proc, str(tmp_path), "theta", (0, 0), (1, 1), vertical_coord=vertical_coord
        )
        return calls

    def test_pressure_levels_are_not_frozen_at_time_zero(self, tmp_path) -> None:
        calls = self._run(tmp_path, "pressure")
        assert len(calls) == 2
        assert all(c["precomputed_levels"] is None for c in calls)

    def test_model_levels_are_resolved_once(self, tmp_path) -> None:
        calls = self._run(tmp_path, "modlev")
        assert all(c["precomputed_levels"] is not None for c in calls)


class TestNeighbourCache:
    def test_least_recently_used_entry_is_evicted(self, monkeypatch) -> None:
        monkeypatch.setattr(cross_section_module, "_PATH_NEIGHBOR_CACHE_MAX", 2)
        cross_section_module._PATH_NEIGHBOR_CACHE.clear()
        plotter = MPASVerticalCrossSectionPlotter()
        grid_lon = np.linspace(100.0, 102.0, 50)
        grid_lat = np.linspace(0.0, 2.0, 50)

        def path(offset: float):
            lons = np.linspace(100.2, 101.8, 5) + offset
            return plotter._precompute_path_indices(
                grid_lon, grid_lat, lons, np.full(5, 1.0)
            )

        first_a, first_b = path(0.0), path(0.01)
        assert path(0.0) is first_a  # hit: A becomes most recently used
        path(0.02)  # evicts B, the least recently used
        assert path(0.0) is first_a
        assert path(0.01) is not first_b
        cross_section_module._PATH_NEIGHBOR_CACHE.clear()


class TestSourceUnits:
    def test_conversion_starts_from_file_units(self) -> None:
        plotter = MPASVerticalCrossSectionPlotter()
        values, metadata = plotter._convert_and_clip_data(
            np.array([10.0]), "qv", source_units="g kg^{-1}"
        )
        np.testing.assert_allclose(values, [10.0])  # already g/kg: no extra x1000
        assert metadata["units"] == "g/kg"

    def test_source_units_helper(self, regional_case) -> None:
        proc = regional_case["proc"]
        proc.dataset["theta"].attrs["units"] = "K"
        assert MPASVerticalCrossSectionPlotter._source_units(proc, "theta") == "K"
        assert MPASVerticalCrossSectionPlotter._source_units(proc, "missing") is None
        mock_proc = MagicMock()
        assert MPASVerticalCrossSectionPlotter._source_units(mock_proc, "theta") is None
