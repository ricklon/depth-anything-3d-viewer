// Lengths are metres everywhere inside the page. This file reads and shows them.

const METRES = { mm: 0.001, cm: 0.01, m: 1, in: 0.0254, ft: 0.3048 };
const NAMES = {
  mm: 'mm', millimeter: 'mm', millimetre: 'mm', cm: 'cm', centimeter: 'cm', centimetre: 'cm',
  m: 'm', meter: 'm', metre: 'm', in: 'in', inch: 'in', inche: 'in', '"': 'in', '”': 'in', '″': 'in',
  ft: 'ft', foot: 'ft', feet: 'ft', "'": 'ft', '’': 'ft', '′': 'ft',
};
// 11, 11.5, .5, 1/2, 11 1/2 or 11-1/2, then an optional unit.
const PART = /^\s*(?:(\d+)(?:\s+|\s*-\s*)(\d+)\s*\/\s*(\d+)|(\d+)\s*\/\s*(\d+)|(\d+\.?\d*|\.\d+))\s*([a-z]+|["”″'’′])?\.?/i;

/** Metres from text such as 1in, 11 1/2", 25.4 mm or 1' 2". Null if it is not a length. */
export function parseLength(text, defaultUnit) {
  let rest = text.trim();
  let total = 0;
  let parts = 0;
  let previous = null;
  while (rest) {
    const match = PART.exec(rest);
    if (!match) return null;
    const [whole, mixed, top, bottom, upper, lower, decimal, name] = match;
    const key = name?.toLowerCase();
    const unit = key ? NAMES[key] ?? NAMES[key.replace(/s$/, '')] : parts ? null : defaultUnit;
    // Only feet then inches may be combined, so that "1 2 in" is not silently added up.
    if (!unit || parts > 1 || (parts && !(previous === 'ft' && unit === 'in'))) return null;
    const number = decimal !== undefined ? Number(decimal)
      : mixed !== undefined ? Number(mixed) + top / bottom : upper / lower;
    total += number * METRES[unit];
    previous = unit;
    parts += 1;
    rest = rest.slice(whole.length).trim();
  }
  return Number.isFinite(total) && total > 0 ? total : null;
}

export function formatLength(metres, unit) {
  if (unit === 'in') {
    const inches = metres / METRES.in;
    return inches < 120 ? `${inches.toFixed(inches < 10 ? 2 : 1)} in` : `${(metres / METRES.ft).toFixed(1)} ft`;
  }
  return metres < 1 ? `${(metres * 1000).toFixed(metres < 0.1 ? 1 : 0)} mm` : `${metres.toFixed(2)} m`;
}

/** A length that may be negative, always with its sign. */
export function formatSigned(metres, unit) {
  const text = formatLength(Math.abs(metres), unit);
  return Number.parseFloat(text) === 0 ? text : `${metres < 0 ? '−' : '+'}${text}`;
}

/** A plain number for CSV, in millimetres or inches. */
export const toUnit = (metres, unit) => metres / METRES[unit];
