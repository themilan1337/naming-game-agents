// Pixel sizes of the figure files in public/figures (width and height attributes stop the page from jumping while
// an image loads). Every file is at least twice the width it is shown at, so figures stay sharp on a 2x screen.
const SIZES: Record<string, [number, number]> = {
  'fig8_two_levels.png': [2912, 2054],
  'fig5_overview.png': [1716, 1768],
  'fig6_convergence.png': [2080, 1755],
  'fig7_critical_mass.png': [1716, 1768],
  'fig7b_critical_mass_2018.png': [1716, 1768],
}
const PANEL: [number, number] = [1560, 728] // fig5_<model>.png

export interface Plate {
  src: string
  alt: string
  width: number
  height: number
}

export function plate(src: string, alt: string): Plate {
  const [width, height] = SIZES[src] ?? PANEL
  return { src, alt, width, height }
}
