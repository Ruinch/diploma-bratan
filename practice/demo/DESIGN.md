# Model playground design

## Purpose

A local research instrument for a thesis author: enter one HTTP request, compare three real trained classifiers, inspect uncertainty and saved experiment evidence. The interface must make incorrect and uncertain predictions visible. It must not present this prototype as a production WAF.

## Direction

Quiet technical workbench with a request editor on the left and one shared comparison surface on the right. Saved scientific results are a secondary disclosure. Native HTML and CSS; no new framework or official brand design system is claimed.

`DESIGN_VARIANCE: 4`, `MOTION_INTENSITY: 2`, `VISUAL_DENSITY: 6`.

Use the existing neutral/green laboratory palette. One accent guides the main action; amber communicates referral, red communicates errors. Keep status text alongside color. System and manual light/dark themes apply to the whole page.

## Typography and layout

- System sans for reading and controls; monospace for request text and model identifiers.
- Tabular numerals for probabilities, metrics and times.
- Compact heading hierarchy, readable labels, no decorative section numbering or invented metrics.
- Desktop: unequal request/comparison columns. Mobile: one column, with model outputs stacked.
- Small corner radii and sparse dividers organize real controls and evidence. Avoid decorative glowing panels.

## Interaction

- Examples only fill the form; comparison always invokes saved models.
- Clear stale results when inputs change. Disable inputs during inference.
- Keep a visible keyboard focus, clickable labels and live status messages.
- Long URL/body text stays inside its editor. All request and server text is rendered as text.
- Keep the session fragment when using the skip link.
- Subtle hover/press feedback only, with reduced-motion support. No automatic decorative animations.

## Scientific meaning

Probability of a class is not a probability that the answer is correct. Bayesian MI is parameter uncertainty conditional on fitted features. Show the fixed referral criterion and threshold without changing them. State whether a saved maximum-probability comparison is before or after calibration. Current sequential inference times and the saved benchmark have different measurement scopes.

## References used

- [Taste Skill](https://github.com/Leonxlnx/taste-skill): brief inference and applicable visual checks; its marketing-page rules do not replace product/data interface requirements.
- [Vercel Web Interface Guidelines](https://github.com/vercel-labs/web-interface-guidelines): forms, focus, async feedback, typography and responsive behavior.
- [Awesome DESIGN.md](https://github.com/VoltAgent/awesome-design-md): documenting a consistent design direction, tokens and component behavior; the Replicate reference is relevant to a tool that accepts an input and returns model results.
- [GSAP skills](https://github.com/greensock/gsap-skills): motivated motion and reduced-motion principles; this compact screen uses native CSS state feedback.
- [Make Interfaces Feel Better](https://github.com/jakubkrehel/make-interfaces-feel-better): hit areas, optical spacing, numeric alignment and restrained feedback.
