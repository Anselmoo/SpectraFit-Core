---
icon: lucide/book
description: The stable, __all__-driven spectrafit_core surface — solvers, forward evaluation, result types, graph/parameter types, and solver configuration.
tags:
  - Solvers
  - Python
---

# Python: core API

This page documents the stable, `__all__`-driven surface of `spectrafit_core` —
the contract a library user should rely on. The 53 shape-factory functions
(`gaussian`, `lorentzian`, `voigt`, …) are documented separately on
[Shape factories](shape-factories.md) since they are intentionally excluded
from `__all__`.

## Solvers

::: spectrafit_core.fit
::: spectrafit_core.fit_fast

## Before a fit

::: spectrafit_core.describe
::: spectrafit_core.FitDescription
::: spectrafit_core.RequestProblem

## Bands of a fitted curve

::: spectrafit_core.bands
::: spectrafit_core.Bands

## Forward evaluation

::: spectrafit_core.evaluate
::: spectrafit_core.evaluate_components

## Result types

::: spectrafit_core.FitResult
::: spectrafit_core.DatasetSlice
::: spectrafit_core.DerivedQuantity
::: spectrafit_core.Stationarity
::: spectrafit_core.Regularisation
::: spectrafit_core.RngRecord
::: spectrafit_core.SearchMinimum
::: spectrafit_core.IterationRecord
::: spectrafit_core.ResultWarning
::: spectrafit_core.OperatorRun

::: spectrafit_core.OdeSolve
::: spectrafit_core.RelationResult

## Model dispatch

::: spectrafit_core.ModelType
::: spectrafit_core.ModelNodeSpec
::: spectrafit_core.ReferenceTable

## Solver configuration

::: spectrafit_core.FitOptions
::: spectrafit_core.Budget

## Graph / joint-fit types

::: spectrafit_core.FitGraph
::: spectrafit_core.GlobalFitGraph
::: spectrafit_core.ExprEdge
::: spectrafit_core.Operator
::: spectrafit_core.Relation

## Input data

::: spectrafit_core.MeasurementData
::: spectrafit_core.BandedNoise

## Errors

[Handling errors](../../how-to/handling-errors.md) shows what to catch.

::: spectrafit_core.exceptions
    options:
      members: false
      show_root_heading: false
      show_root_toc_entry: false

::: spectrafit_core.SpectraFitError
::: spectrafit_core.SpecError
::: spectrafit_core.ParseError
::: spectrafit_core.OutOfTableError
::: spectrafit_core.PayloadTooLargeError
::: spectrafit_core.EngineError
::: spectrafit_core.InternalError

## Storage

::: spectrafit_core.WireEnvelope

## Parameters

::: spectrafit_core.Parameter
::: spectrafit_core.ParameterResult

## Compose builder

::: spectrafit_core.compose
::: spectrafit_core.ComposeBuilder
