# Browser UI

Choose a camera, change settings and view live depth in your browser.

```bash
uv sync --extra ui        # once; add --extra screen / --extra da3 if you use them
uv run da3d ui
```

Open <http://localhost:7870>, choose a source and press **Start**. The first time, your
browser asks for permission to use the camera.

On WSL, open the page in your normal **Windows** browser. It uses Windows cameras directly, so
`usbipd` is not needed. A camera attached to WSL is hidden from Windows; return it with
`usbipd detach --busid <id>`.

## Use it from your other devices

The page only answers to `localhost`. With [Tailscale](https://tailscale.com) you can open it from
your own phone, tablet or laptop. Browsers only allow the camera over HTTPS, which Tailscale Serve
provides; turn on HTTPS certificates for your tailnet first.

```bash
uv run da3d ui --allow-host mypc.example.ts.net   # this computer's full Tailscale name
tailscale serve --bg 7870                         # turn off: tailscale serve --https=443 off
```

Then open `https://mypc.example.ts.net`.

- The page uses the camera of the device that shows it, so calibrate each device. For phones, see
  [Measure with a phone](#measure-with-a-phone).
- If a page does not load, or misbehaves, add `--log`. It prints what each device asks for, and any
  problems that its page reports. No line at all means that the device never reached this computer.
- Sessions and calibrations stay in each browser. Move sessions with **Save to file**.
- One live view works at a time. Starting another stops the first.
  A phone's 3D photo does not: the phone asks you to press **Stop** on the computer, and the computer says that a phone is waiting.
- There is no login. Anyone your tailnet's rules let reach this computer can use the page. Do not use
  Tailscale Funnel, which would open it to the internet.

## Measure with a phone

On a small screen the page shows one step at a time, with one large key for the next one. Everything
else is under **More**, and your heights are under **Results**.

1. **Start camera**, and allow it. The rear camera is used; choose another under **More**.
2. **Set up this camera**, the first time only. Clear the mat and take one picture from a low angle.
   The grid sheet printed from here is recognised by itself. On another mat, touch the 4 corners of a
   block of squares: drag to aim with the magnifier, then lift your finger. Pinch to zoom in first.
   Check the number and size of the squares, then press **Match the mat**. Or press **Use a card** to
   set up with a bank card or a sheet of paper instead.
3. **Take picture 1** of the objects, from above, with bare squares around them. The mat is usually
   found by itself.
4. **Slide sideways** without touching the objects, then hold still. The screen flashes, with a sound
   (and a buzz on Android), when picture 2 is kept.
5. **Measure:** touch a corner or mark. **Scan object** makes a height map to export.

The first measurement on a new phone should be something you know the height of. Enter it under
**Results**, in **Measured by hand**, and press **Calibrate**. One tilted picture gets the focal length
close; a known height makes it exact.

No mat? Lay a bank card, or a sheet of Letter or A4 paper, flat beside the objects. Press **No mat?** on a
phone, or choose it under **Zero level** on a computer. Setting up the camera with a card chooses it for
you. Its top is then 0 mm. Keep all of it in both pictures, near the middle, and look down on it rather
than from a low angle. In simulated pictures, heights within 100 mm of a card were usually about 1 mm off,
and 2 mm at worst, if the focal length is right. A mat is more exact. Or choose **Print a grid** (under **More** on a phone), and print it at 100%. It has two pages:

| Page | Squares | Use it for |
|------|---------|------------|
| Grid sheet | 8 by 11, 20 mm each | Setting up a camera, and measuring objects placed on it |
| Grid card, the size of a bank card | 7 by 4, 10 mm each | Measuring away from your desk, with a camera that is already set up |

In simulated phone pictures of a 30 mm block, heights were within about 1 mm on the sheet and 2 mm beside
the card. The card is too small to set up a camera. If the number of squares is counted wrong, type it.

For a 3D photo, choose **3D photo**, press **Start camera**, then **Take 3D photo** and hold still until the
flash. The camera turns off, and you can drag to turn the photo and pinch to zoom. A phone sends this one
picture, not live video. If the connection fails, **Try again** uses the same picture. The shape is an
estimate from one picture, so use two pictures to measure.

**Save** keeps the 3D photo as a `.glb` file in your downloads, and **Open** (shown before the camera starts)
brings it back. Other 3D apps, such as Blender and Windows 3D Viewer, open the same file. With **Metric
depth** on, its sizes are in metres. On a computer the keys are **Save 3D photo** and **Open 3D photo**.

To open the page from an icon, use **Install as an app** under **More**, or your browser's own menu
(**Add to Home Screen** on an iPhone). The phone keeps a copy of the page, so it opens on a poor
connection too. Measuring still needs the computer that runs `da3d ui`.

If the camera is blocked, allow it for the page (the icon beside the address) and for the browser in
the phone's own settings.

Pictures are taken 3 seconds after you press the key, so that you can move your hand away and hold still.
Each second beeps. Press **Timer: 3 s** on the picture to turn this off; the phone remembers it. Enter or
Space on a Bluetooth keyboard takes the picture at once, and so does a shutter remote that sends Enter.
Browsers usually keep the phone's volume buttons to themselves.

Turn off **Keep it automatically** under **More** to press **Keep this picture** yourself.
**Keep sliding** carries on after a picture was kept, to improve on it.

## Sources

| Source | Use it for |
|---|---|
| Cameras | Any camera your browser can see, listed by name |
| Test pattern | Checking everything works without a camera |
| Open image or video… | Repeatable tests with the same footage |

`http://localhost:7870/?source=C920&autostart=1` opens the first camera whose name contains
"C920" and starts it. `source=pattern` also works.

## Settings

| Setting | Effect |
|---|---|
| View | 3D mesh, points, the camera picture, or flat depth |
| Model quality | Faster or more detailed depth |
| Depth strength | How far near objects stand out (relative depth only) |
| 3D detail | Density of the 3D surface |
| Trim stretched edges | Hides the surface stretched between near and far objects. Browser only |
| Metric depth | Estimated real distance; needs the metric model (see `MODELS.md`) |
| Focal length | Your camera's focal length in pixels at the shown frame size |

Drag to rotate, scroll to zoom, right-drag to pan. The bar at the bottom shows the closest
terminal command. Check its `--camera-id`: terminal commands number cameras themselves.

## Measuring

The toolbox above the picture has every tool. Tools that do not suit the current mode are greyed out;
point at one to see why.

| Group | Tools | Needs |
|---|---|---|
| **Live view**: Estimate | Distance and size, Set surface, Calibrate from grid, Calibrate from object | The metric model. Rough sizes only |
| **Two pictures**: Measure | Height, Distance, Scan object, Trace object, Scan everything | Two pictures of a grid |
| Export | Height map, normal map, photo, outline, 3D model | A scan |

### Estimates from the live view

Press **Distance and size**. This opens the camera picture and turns on metric depth.

- **Click** for the distance at that spot (the median of a 5×5 pixel patch).
- **Drag a box** around an object for its distance, width and height.

Each reading joins the list with its **Recorded** value and the value there **Now**. Rename it,
delete it, or download the list as CSV. A reading marks a fixed place in the picture; it does not
follow an object that moves. To measure a still picture, press **Stop** first.

### Units

Choose **Inches** or **mm** for everything shown and for the CSV. Length boxes also accept a typed
unit, which wins over that choice: `1in`, `11 1/2"`, `25.4 mm`, `2.54 cm`, `1' 2"`. A bare number
uses the chosen unit.

### Calibrate first

Uncalibrated metric depth is an estimate and can be wrong by several times. Calibration corrects
every reading from that camera, including earlier ones, and is remembered in this browser.

**From a grid** (best): use a cutting mat or any flat grid of squares.

1. With the mat in view, press **Calibrate from grid**. The picture freezes.
2. Click the four outside corners of a block of squares, in any order. Near enough is fine.
3. Enter how many squares the block has each way and the size of one square.
4. If you can, measure from the lens to the mat at the middle of the picture and enter that too.
5. Press **Find grid**. Green dots should sit on the grid's corners. Then press **Apply**.

Without a tape measure the camera must look at the mat at an angle (about 10° or more). Expect
distance within roughly 10%, because lens distortion also looks like perspective.

**From an object of known size:** press **Calibrate from object** and choose a bank card, Letter or A4
paper, the printed grid sheet, or another rectangle whose sides you enter. Lay it flat on a surface of
another colour, tilt the camera by 30 to 45°, and press **Take picture**. The page finds the corners by
itself. Check that the outline fits and that the distance is about right, then press **Use this**.

- If it cannot find the object, mark its four corners on the picture.
- From straight above, enter the distance from the lens to the middle of the object.
- **Drag a box instead** works with any flat object that faces the camera. Enter its width and its
  distance from the lens. Both are needed, because a small object nearby looks the same as a large one
  far away.

To correct a reading you already have, press **Calibrate** on its row.

Either method also sets up the camera for **Two pictures**. Measuring there still needs a grid under the
objects, which is what counts as zero height.

Calibrate again if the camera or the surface moves. One calibration works best near the distance
where it was made. Do not rely on it where accuracy matters for safety or fit.

### Heights above a surface

1. Calibrate from a grid lying on the surface, so that the camera's tilt is allowed for. Without it,
   the surface is assumed to face the camera squarely.
2. Press **Set surface** and click the surface. That spot becomes zero. **Set as surface** on any
   row does the same.
3. Click or box other things. Each shows X (right), Y (up the picture) and **Height**: `+` is above
   the surface, towards the camera, and `−` is below it.
4. To scale heights to match one you know, press **Calibrate** on that object and enter it under
   **Height above or below the surface**.

**Heights of small objects are not reliable.** The model judges depth from appearance. At about
300 mm, a thin caliper and a 50 mm block have read nearly the same height, and flat mat has been
more than 10 mm out, so one correction cannot fix every object. Use heights to compare clearly
different distances, not to measure parts.

### Accurate heights from two pictures

**Two pictures** does not use the depth model. Tall points shift more than low ones when
the camera moves, and the grid turns that shift into a height.

1. Calibrate each camera you will use with **Calibrate from grid** or **Calibrate from object**,
   entering a tape-measured distance. A focal length that is 5% out makes heights about 5% out.
2. Press **Two pictures** in the toolbox. The camera shows where the next picture will go. Press **Take picture 1**.
3. Keep the objects still. Move the camera about 100 mm sideways, at a similar distance, and take
   picture 2. A second calibrated camera works too: choose it under **Source** and press **Start**.
4. Click the four outside corners of the same block in both pictures. Click the same corner first in
   both; the others can be in any order. Every corner must be on bare grid, not on an object. Avoid
   a block with equal sides, because starting at the wrong corner cannot be detected.
5. Enter the block's size and press **Match grids**.

   The page remembers the last matched grid. If your mat has something to recognise, such as numbers
   or a logo, it finds the same block in new pictures and steps 4 and 5 are done for you. Check that
   the dashed block is on the same squares in both pictures. If not, press **Change**, then **Click corners again**.
6. Coloured points appear where the page found the same spot in both pictures: blue is on the grid,
   red is the highest. In picture 1, click one, or any other corner or mark, to add its height.

#### Use the live camera as picture 2

Instead of taking picture 2, press **Use live camera** after picture 1. The right side then shows the
camera, and the page follows the mat to work out where the camera is.

1. Slide the camera sideways without touching the objects. The bar beside **Keep this picture** shows how
   far it has moved, out of the distance that gives good heights: a third of its height above the mat.
2. Hold it still. The page only measures when the camera moves less than 5 mm between updates, because
   moving pictures are blurred.
3. Click corners or marks in picture 1. Their heights update, about once or twice a second, whenever you
   hold still. **1-pixel error** shrinks as you slide further.
4. Press **Keep this picture** when you are happy. The last steady picture becomes picture 2, the coloured
   points appear, and the session saves itself. **Scan object**, **Trace object** and **Scan everything**
   keep the picture for you.

The mat must have something to recognise, such as numbers or a logo. If the page cannot see it, because a
hand is in the way for example, the last heights stay until it can. The objects must stay where they were in
picture 1; if one moves, take picture 1 again. **Use live camera** after keeping a picture carries on with the
same points. At most 40 points are followed; older ones keep their last height.

#### Leaving and finding points

**Live view** in the toolbox leaves this mode. Your session stays as it is. All results are in one table,
and **Download CSV** saves them together.

There is no surface to set here: the grid is 0 mm. **Set surface** belongs to the single-picture
measurements, whose heights are only estimates.

Plain surfaces have nothing to match, so the page asks for help instead of guessing. After clicking a
plain spot, click a coloured point on the same flat, level surface: the spot takes its height and is
listed as "same as" that point. Nothing checks that they really are level, so choose with care.

You can also click an edge in picture 1, then where the dashed line crosses the same edge in picture 2. Choose an edge that runs
across the line, not along it. Or put a pen mark on a piece of tape and take the pictures again. A
few coloured points can still be wrong, mostly on shiny parts and outlines, so check a height with a
second point. Shift-click in picture 1 to match any point by hand.

Height is measured from the grid. The table also shows how far the height would move if a click
were one pixel off; moving the camera further reduces it. Pick points that look the same from both
sides: rounded edges and shiny surfaces do not.

To check a result, type the real height under **Measured by hand**; **Off by** shows the difference.

If all heights are off by a similar percentage, the focal length is wrong. Measure one tall, sharp
point with a caliper, type its height and press **Calibrate** beside it. This corrects every height
and the saved calibration for that camera. Then check an object of a different height: the one you
calibrated from will always look right.

#### Measure a distance

Press **Distance**, then click both ends in picture 1. An end can be a point you already
measured or a new corner or mark. The table shows the straight line between them, its length along the
grid and the height difference. Type the real length under **Measured by hand** to compare.

Once an object is scanned, an end can be anywhere on it: places with nothing to match take their
height from the scan and say "from scan". Deleting a point also deletes its distances.

#### Scan a whole object

A scan gives a height for every pixel of one object instead of the points you click.

1. Match the grids as above.
2. Press **Scan object** and click the middle of it in picture 1. The page finds its outline from
   its height and colour, and colours the object: blue is low, red is its highest part.
3. If the outline is wrong, press **Trace object** and click around the edge. Click the first point
   again, or double-click, to finish. Trace objects that touch each other, because their outlines can
   be joined. Backspace removes the last point.
4. Point at the object to read a height. **Points**, in the scan's row, saves X, Y and height for every
   pixel as CSV, with 1 under `measured`, or 0 where the height was filled in from around it.

**Scan everything** maps all that both pictures show instead of one object.

The object needs some print or texture. Paler areas matched nothing and were filled in, so do not
trust detail there. If more than 80% would be filled in, the page refuses; add tape or pen marks.
The last few pixels along every edge are always filled in, because they see object and grid mixed.

Heights are of the top surface. Undersides, and walls that one camera cannot see, are missing. On a
drawn insert-like shape with known heights, half of the heights were within 0.3 mm and 95% within
0.6 mm, not counting the last few pixels at the edge. Length and width were within about 2 mm. Expect
worse from real pictures: on a real insert, after a camera move of only 45 mm, two heights were 1 and
3 mm low.

Moving the camera further makes heights finer. The scan's row shows how much one pixel of mismatch
matters: at 450 mm away it was about 7 mm after a 45 mm move, and about 2 mm after 150 mm.

#### Export

**Export…** turns the scan into files, all seen from straight above and to scale, in one zip:

| File | Use |
|---|---|
| `height_map.png` | Bump or displacement map, 16-bit. Black is the grid; the README gives the height of white |
| `normal_map.png` | Surface direction for lighting, OpenGL style (green up) |
| `photo.png` | Straightened photo that lines up with both maps |
| `outline.svg`, `outline.dxf` | The edge at real size, for CAD or cutting |
| `model.stl` | Solid from the grid up to the surface, in mm |
| `measurements.csv` | Everything in the results table |

Slopes exaggerate noise, so the maps and the model are smoothed. The page picks strong smoothing if
the camera moved too little for fine detail. One pixel covers about 0.7 mm from 450 mm away, so fine
texture is missing. The model has straight sides and a flat base: hollows underneath, such as below
an arch, are filled. Measure a printed or cut copy before relying on its size.

#### Sessions

A session is one pair of pictures with your grid clicks, heights, hand measurements and scan. It saves
itself in this browser as you work, once both pictures are taken.

- Type a name under **Session** so that you can find it again.
- Choose one under **Saved sessions** to return to it. No camera or model has to be running. The page
  works the heights out again from the pictures.
- **New session** clears the page for the next objects. Once you have measured heights, taking a new
  picture or changing the grid also starts another session, so the earlier heights are kept.
- **Save to file** makes a copy to back up or move to another browser, and **Open file** adds one to
  your sessions. The file contains your photos, so look at them before sharing it.

Sessions belong to one browser and one address, so use the same `localhost` address each time.
Clearing the site's data in the browser deletes them. Save the ones that matter to a file.

### Recommendations

With one camera that you move by hand:

- Calibrate once from a known height. Do it again only if a known object reads more than 2 mm off.
- Take two new pictures for every new arrangement, and fit as many objects as you can into each pair.
- Press **Use live camera** to see when you have moved far enough.
- Slide the camera 100 to 150 mm sideways at about the same height. It need not return to the same spot.
- Keep every object, and the same block of bare grid, in both pictures.
- Include one object of known height as a check.
- Put a pen cross on tape on plain surfaces.

For frequent measuring, two fixed cameras about 100 mm apart would avoid moving anything. This works
now by changing **Source** between pictures, after calibrating both cameras. Not built yet:

- One button that takes both pictures.
- Correcting the 3D view with measured points, so the model only fills in the shape between them.
- Measuring the length and width of flat objects from one picture, using the grid.

Do not rely on one picture for the height of small objects. In a test on two desk photos, with the grid
as zero and a 50 mm part setting the scale, the small models read a 12 mm caliper as anything from 0 to
79 mm. They judge depth from appearance, which suits rooms better than objects seen from above.

Distance is measured straight out from the camera, not along a slant to the edges of the picture.
A box's size assumes the object faces the camera, and its distance comes from the middle of the box.
Without metric depth, readings only compare near and far within one frame.

## Print a lithophane

Any 3D view can be printed as a lithophane in two pieces: a **white panel** with a raised picture, and
a thin **colour sheet** that goes behind it. In daylight you see the relief. With a light behind both,
you see the photo in colour. The panel also works alone, in black and white.

You need a printer that can use four filaments in one print: cyan, magenta, yellow and white, made for
light to pass through. Sets sold as "CMYK" for lithophanes have white as the fourth. The files are
centred for a 270 × 270 mm bed, such as a Snapmaker U1.

1. Take or open a 3D photo and press **Lithophane**. Choose the size, then **Download**. On a phone, then
   open the page on your computer and press **Get the last lithophane**: the app keeps it until it stops.
2. Unpack the zip. In Orca, choose your printer, the 0.08 mm process and the filaments in this order: cyan,
   magenta, yellow, white.
3. Use **File > Open Project** for each `.3mf` file. Open it as a project, not as geometry only, because the
   pieces carry their own layer height, 100% infill and brim. Do not scale them or lay the panel down.
4. The first time, print **3 Test card** and hold it in front of the light. For each colour, find the first
   step that is strong enough, enter the three numbers under **Layers for full colour**, and download again.
5. Stack them: light, colour sheet with its colours facing you, panel with its raised side facing you.

| Choice | Effect |
|---|---|
| Size | 144 × 108 mm, or 72 × 54 mm for a test. Tall photos are printed upright. The edges of other shapes are cut off |
| Nozzle | 0.4 mm is enough. 0.2 mm gives finer detail but takes more than twice as long |
| Raised by | More relief moves the panel's back away from the colours, which makes them softer |

Orca's estimates for a Snapmaker U1 and a 144 × 108 mm photo: the panel 2 h 40 min and the sheet 1 h 18 min
with a 0.4 mm nozzle, or 6 h 53 min and 3 h with a 0.2 mm nozzle. The test card takes 42 min.

The preview is an estimate. It uses Polymaker's published colours and a guess at how strong each layer is.

## Privacy

The server only accepts connections from this computer and rejects requests from other websites.
Live frames go from your browser to the model and are not saved. **Save snapshot** and
**Save to file** download pictures through your browser. Two-picture sessions, including their
pictures, stay in this browser's storage until you press **Delete session** or clear the site's data.
To recognise your mat, the last matched picture 1 is kept there too. Single-picture measurements stay
in the browser tab until you close it. The app keeps the last lithophane in memory until it stops, and any device
that can open the page can fetch it. The page loads nothing from the internet.

## Limits

- A session keeps one scanned object. Scanning another replaces it.
- One page can use the model at a time; a newer tab takes over.
- Recording, two cameras at once, parallax and screen capture are only in the terminal commands.
- Snapshots do not include measurement marks.

## Testing

```bash
uv run pytest tests/test_web_server.py            # server, no browser needed
uv run playwright install chromium                # once
uv run pytest -m browser                          # the real page, with a fake model and camera
```
