# MPIE Neural Lab

A mobile-friendly visualization prototype for the Manhwa Panel Intelligence Engine.

## Current capabilities

- Animated conceptual neural-network visualization.
- Honest training telemetry placeholders (no fabricated model metrics).
- Local browser image preview; selected images are not uploaded.
- Responsive neural activity, training telemetry, and vision sandbox sections.

## Important

The animated network is a conceptual simulation, not a live trace of trained model weights. The training dashboard and panel analysis pipeline are not connected to a trained MPIE model yet.

## Deploy

This repository includes a GitHub Actions workflow to publish the static site with GitHub Pages. In the repository settings, set **Pages → Build and deployment → Source** to **GitHub Actions**. The workflow will deploy on pushes to the default branch.
