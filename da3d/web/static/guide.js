// What a phone shows while measuring from two pictures: one step at a time.

const key = (label, act = '') => ({ label, act });

/**
 * state describes the two pictures; see PairHeights.guide. Returns the step's number (or
 * null outside the count), title and text, the large key, and the small one or null.
 * A key without an act only says what is going on.
 */
export function nextStep(state) {
  const step = (number, title, text, main, side = null) => ({ number, title, text, main, side });
  const { first, second, live, running, marked, base } = state; // base is what replaces the mat, such as 'card', or ''.
  const zero = base || 'mat';

  if (state.locating) return step(2, `Find the ${zero}`, 'Looking for the mat…', key('Looking…'), key('Start again', 'again'));
  if (!first) {
    if (!running) {
      return step(1, 'Start the camera', state.known
        ? (base ? `Lay the ${base} flat beside the objects, on the same surface.` : 'Put the objects on the mat, with bare squares around them.')
        : 'Your browser will ask to use the camera. Choose Allow.', key('Start camera', 'start'));
    }
    if (!state.known && base) return step(null, 'Set up this camera', `Use the ${base} for this too. The page finds it by itself.`, key(`Set up with the ${base}`, 'object'), key('Use a mat', 'base'));
    if (!state.known) {
      return step(null, 'Set up this camera', 'Show only the mat, from a low angle: the far squares should look much smaller than the near ones.',
        key('Take setup picture', 'take'), key('Use a card', 'object'));
    }
    return step(1, state.justSetUp ? 'Camera is ready ✓' : 'Take picture 1', base ? `Lay the ${base} flat beside the objects. Hold the phone above, with all of the ${base} near the middle.`
      : 'Hold the phone over the objects, with bare squares in view.', key('Take picture 1', 'take'), base ? key('Use a mat', 'base') : key('No mat?', 'base'));
  }

  if (!state.gridDone) {
    const number = state.setup ? null : 2;
    const index = live || state.setup || marked[0] < 4 ? 0 : 1;
    const count = marked[index];
    if (count < 4 && (index === 0 || second)) {
      const text = base ? `${count ? 'Now its other corners. Rounded is fine.' : `The ${base} was not found. Touch its 4 corners, going around it. Rounded corners are fine. Or start again with all of it in view.`}`
        : count ? 'Now the other corners of the same block.'
        : index ? 'Mark the same block as in picture 1, starting at the same corner.'
          : 'Touch a corner of a block of bare squares. Drag to aim, then lift. Pinch to zoom in.';
      return step(number, `Mark the ${zero}`, text, key(`${count} of 4 corners`),
        count ? key('Undo', 'undo') : state.setup || base ? key('Start again', 'again') : key('No mat?', 'base'));
    }
    if (base && (live || second)) {
      return step(number, `Find the ${base}`, 'Do the marks fit its corners?', key(state.matching ? 'Looking…' : 'Try again', state.matching ? '' : 'match'), key('Undo', 'undo'));
    }
    if (live || state.setup || second) {
      return step(number, 'Check the squares', 'How many squares are inside the block, and how big is one?',
        key(state.matching ? 'Matching…' : 'Match the mat', state.matching ? '' : 'match'), key('Undo', 'undo'));
    }
  }

  const results = state.results ? key(`Results (${state.results})`, 'results') : null;
  if (!state.ready || live) {
    if (!running) return step(3, 'Slide sideways', 'The camera is off.', key('Start camera', 'start'), results);
    if (!live) return step(3, 'Slide sideways', 'Picture 2 is missing.', key('Slide to picture 2', 'slide'), results);
  }
  const cancel = key('Cancel', 'cancel');
  if (state.scanning) return step(4, 'Scan an object', 'This takes a few seconds.', key('Scanning…'));
  if (state.pending) {
    return step(4, state.pending === 'plain' ? 'Nothing to match here' : 'Match by hand',
      state.shown ? 'Touch the same spot. It is on the dashed line.'
        : state.pending === 'plain' ? 'Touch a corner or mark at the same height, or find this spot in picture 2.'
          : 'Now find the same spot in picture 2.',
      state.shown ? key('Touch the dashed line') : key('Find it in picture 2', 'other'), cancel);
  }
  if (state.mode === 'pick') return step(4, 'Scan an object', 'Touch the middle of the object.', key('Touch the object'), cancel);
  if (state.mode === 'trace') {
    return step(4, 'Trace an object', 'Touch points around its edge, in order.',
      key('Finish outline', state.traced >= 3 ? 'finish' : ''), state.traced ? key('Undo', 'undo') : cancel);
  }
  if (state.mode === 'distance') {
    return step(4, 'Measure a distance', state.ends ? 'Touch the other end.' : 'Touch one end: a measured point, or any corner or mark.',
      key(`${state.ends} of 2 ends`), cancel);
  }
  if (live) {
    return step(3, 'Slide sideways', 'Keep the mat in view. Do not touch the objects.',
      key('Keep this picture', second ? 'keep' : ''), results ?? key('Start again', 'again'));
  }
  if (state.peek) return step(4, 'Picture 2 saved', 'Next, measure on picture 1.', key('Show picture 1', 'first'));
  const text = state.notice || (state.mode === 'hand' ? 'Touch any spot, then find it in picture 2.'
    : state.finding ? `${state.captured ? 'Got it. ' : ''}Looking for points to measure…`
      : state.scan ? `Scanned: ${state.scan}. Touch it to read a height.`
        : `${state.captured ? 'Got it. ' : ''}Touch a corner or mark on picture 1 to measure its height. Picture 2 is only for checking.`);
  return step(state.scan ? 5 : 4, state.scan ? 'Measure or export' : 'Measure', text,
    state.scan ? key('Export', 'export') : key('Scan object', 'scan'),
    results ?? (running ? key('Keep sliding', 'slide') : null));
}
