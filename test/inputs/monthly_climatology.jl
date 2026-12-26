using Terrarium
using Terrarium: grid_cell_average_ignoring_nan, regrid_ignoring_nan, monthly_climatology_time_series, monthly_climatology_times
using Terrarium: block_average, records_per_period
using Test

using Oceananigans.OutputReaders: Cyclical
using Oceananigans.Units: Time, days

import RingGrids

@testset "Asset regridding and time averaging" begin
    NF = Float32
    # a fine "native" full grid and a coarser target grid, as for the ERA5-Land assets
    native_grid = RingGrids.FullClenshawGrid(32)
    rings = RingGrids.FullGaussianGrid(4)
    native_npoints = RingGrids.get_npoints(native_grid)
    _, native_lat = RingGrids.get_londlatds(native_grid)
    # "ocean" (undefined) in the southern hemisphere south of 30°S
    ocean = native_lat .< -30
    _, target_lat = RingGrids.get_londlatds(rings)

    @testset "grid_cell_average_ignoring_nan" begin
        # a constant field with NaN over the "ocean" averages to the constant wherever a cell contains data
        data = ifelse.(ocean, NF(NaN), NF(2))
        native = RingGrids.Field(reshape(data, :, 1), native_grid)
        averaged = grid_cell_average_ignoring_nan(rings, native; fill_value = NF(-1))
        @test size(averaged) == (RingGrids.get_npoints(rings), 1)
        has_data = averaged.data[:, 1] .!= -1
        @test all(averaged.data[has_data, 1] .≈ 2)
        # cells far south of 30°S contain only ocean and get the fill value; cells far north all have data
        @test all(.!has_data[target_lat .< -45])
        @test all(has_data[target_lat .> -15])
        # without NaN, the result equals the plain grid-cell average
        valid_field = RingGrids.Field(reshape(NF.(native_lat), :, 1), native_grid)
        plain = RingGrids.grid_cell_average!(RingGrids.Field(NF, rings), RingGrids.Field(NF.(native_lat), native_grid))
        @test grid_cell_average_ignoring_nan(rings, valid_field).data[:, 1] ≈ plain.data
        # an all-NaN field gives the fill value everywhere
        all_nan = RingGrids.Field(fill(NF(NaN), native_npoints, 1), native_grid)
        @test all(isnan, grid_cell_average_ignoring_nan(rings, all_nan).data)
    end

    @testset "regrid_ignoring_nan" begin
        data = ifelse.(ocean, NF(NaN), NF(2))
        native = RingGrids.Field(data, native_grid)
        # matching grids return the source unchanged
        @test regrid_ignoring_nan(RingGrids.FullClenshawGrid(32), native) === native
        # coarser target grids use the NaN-aware cell average
        coarse = regrid_ignoring_nan(rings, native)
        @test coarse.grid == rings
        @test isequal(coarse.data, grid_cell_average_ignoring_nan(rings, native).data)
        # finer target grids use NaN-aware interpolation
        fine_grid = RingGrids.FullGaussianGrid(48)
        fine = regrid_ignoring_nan(fine_grid, native)
        @test fine.grid == fine_grid
        _, fine_lat = RingGrids.get_londlatds(fine_grid)
        @test all(fine.data[fine_lat .> -25] .≈ 2)
        @test all(isnan, fine.data[fine_lat .< -35])
        # the source is not modified
        @test isequal(native.data, data)
    end

    @testset "TimeAverage" begin
        # twelve records where the value equals the record number
        data = [NF(m) for i in 1:2, j in 1:3, m in 1:12]
        annual = block_average(data, 12)
        @test size(annual) == (2, 3)
        @test all(annual .≈ 6.5)
        seasonal = block_average(data, 3)
        @test size(seasonal) == (2, 3, 4)
        @test all(seasonal[:, :, 1] .≈ 2)
        @test all(seasonal[:, :, 4] .≈ 11)
        @test_throws ArgumentError block_average(data, 5)

        climatology = ERA5LandMonthlyClimatology()
        @test records_per_period(TimeAverage(climatology, Year(1))) == 12
        @test records_per_period(TimeAverage(climatology, Month(3))) == 3
        @test_throws ArgumentError records_per_period(TimeAverage(climatology, Day(10)))
        @test records_per_period(TimeAverage(ERA5LandForcings(), Day(1))) == 24
        @test_throws ArgumentError records_per_period(TimeAverage(ERA5LandForcings(), Minute(90)))
        @test Terrarium.native_grid(TimeAverage(climatology, Year(1))) == Terrarium.native_grid(climatology)
    end

    @testset "monthly_climatology_time_series" begin
        times = monthly_climatology_times()
        @test length(times) == 12
        @test first(times) ≈ 365days / 24
        @test step(times) ≈ 365days / 12

        # twelve monthly means where the value equals the month number, undefined over the "ocean"
        monthly_data = [ifelse(ocean[i], NF(NaN), NF(m)) for i in 1:native_npoints, m in 1:12]
        monthly = grid_cell_average_ignoring_nan(rings, RingGrids.Field(monthly_data, native_grid); fill_value = zero(NF))
        grid = ColumnRingGrid(UniformSpacing(Δz = 0.5, N = 5), rings)
        fts = monthly_climatology_time_series(monthly, grid)
        @test fts.time_indexing isa Cyclical
        @test fts.time_indexing.period ≈ 365days
        value(t) = vec(interior(fts[Time(t)]))
        land = vec(interior(fts[1])) .!= 0
        @test any(land)
        # mid-month values, linear interpolation, and the cyclic wrap from December to January
        @test all(isapprox.(value(365days / 24)[land], 1; rtol = sqrt(eps(NF))))
        @test all(isapprox.(value(365days / 12)[land], 1.5; rtol = sqrt(eps(NF))))
        @test all(isapprox.(value(0.0)[land], 6.5; rtol = sqrt(eps(NF))))
        @test all(isapprox.(value(365days)[land], 6.5; rtol = sqrt(eps(NF))))
        @test all(isapprox.(value(365days + 365days / 24)[land], 1; rtol = sqrt(eps(NF))))
        # columns without data take the fill value in every month
        @test all(value(180days)[.!land] .== 0)
    end
end
