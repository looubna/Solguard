/** Tailwind for the redesigned screens (left menu, top bar, Overview). The page reset is off so the existing screens
 * keep their own CSS; colours come from the theme variables in src/index.css, so light and dark both work. */
const mix = (v) => `color-mix(in srgb, var(${v}) calc(<alpha-value> * 100%), transparent)`

export default {
  content: ['./src/**/*.{ts,tsx}'],
  darkMode: ['selector', '[data-theme="dark"]'],
  corePlugins: { preflight: false },
  blocklist: ['outline', 'inline'],  // class names the older screens use for their own styles
  theme: {
    extend: {
      colors: {
        // color-mix keeps Tailwind's opacity modifiers working on theme variables (bg-bad/15, border-warn/40, …)
        bg: mix('--bg'), side: mix('--side'), card: mix('--card'), card2: mix('--card-2'), line: mix('--line'),
        ink: mix('--text'), mute: mix('--muted'), accent: mix('--accent'), good: mix('--good'), warn: mix('--warn'), bad: mix('--bad-c'), sky: mix('--sky'),
      },
      fontFamily: { sans: ['"Archivo Variable"', 'system-ui', 'sans-serif'] },
      boxShadow: { card: 'var(--card-shadow)' },
      // the one type scale (index.css --fs-*): caption, meta, body, card title, page title, big number
      fontSize: {
        cap: ['var(--fs-cap)', { lineHeight: '1.35' }], meta: ['var(--fs-meta)', { lineHeight: '1.4' }], body: ['var(--fs-body)', { lineHeight: '1.45' }],
        title: ['var(--fs-title)', { lineHeight: '1.3' }], h: ['var(--fs-h)', { lineHeight: '1.25' }], num: ['var(--fs-num)', { lineHeight: '1.1' }],
      },
    },
  },
}
