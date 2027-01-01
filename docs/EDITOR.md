# Local 3D editor

```powershell
cargo build --release
python editor/server.py
```

Open <http://127.0.0.1:8765/>. The editor uses Three.js 0.170.0 and OrbitControls
vendored in `editor/vendor/`, with the MIT license included. Node, npm, internet
access or installing Python libraries is not needed to view, edit or play a
level. A browser with WebGL 2 is required.

## Layout, Play and live editing

The window follows the usual game-engine layout: **Hierarchy** (left), **Viewport**
(centre), **Inspector** (right) and a **Console / Simulation / Visuals** dock at the
bottom. The splitters between panels can be dragged and the sizes are remembered.

The toolbar has the **Select / Move / Rotate / Scale** tools (`Ctrl+1…4`), a
World/Local space toggle and a snap switch with its step, then the run controls:

| Button | Key | Action |
| --- | --- | --- |
| **Play** | F5 | Start a native simulation of the level being edited |
| **Pause / Resume** | F6 | Freeze the simulation; editing and orbiting keep working |
| **Step** | F10 | Advance one simulator action while paused |
| **Stop** | Esc | End the simulation and return to pure editing |
| **Apply now** | F7 | Push the current edits into the simulation immediately |
| **Restart** | F8 | Start over from the spawn point with the current level |

The speed selector runs the simulation at 0.25×, 0.5×, 1×, 2×, 4×, 8× or **Max**
(as fast as the HTTP interface allows; see the note below). While Play is active,
W/A/S/D, Space, Shift, E, Q, X, R and F drive the agent; the tool shortcuts that
share those keys are used when no simulation is running (`Ctrl+1…4` always works).

**Everything stays editable while the simulation runs.** With **Live edit** on, each
change (a gizmo drag, a number typed in the inspector, a JSON edit, adding or
deleting an object, a variant change) is debounced, sent to the server as
`POST /api/sim/reload`, and the running environment is replaced by one built from
the edited level. Progress is carried over with the native `mrl_adopt` call:
position, velocity, grounded/air state, clock, score, health and avatar always
carry over; per-object tables (collected coins, defeated enemies, switch and
breakable state, moving-platform phases) carry over only while the number of
objects of each kind is unchanged. If you add or delete an object, those tables
start fresh from the level defaults (the status bar says so). A level the
simulator rejects, for instance a half-typed value, is reported in the Console and
the previous simulation keeps running. A gizmo drag holds the reload until you
let go. Turn **Live edit** off to batch edits and apply them with **Apply now**.

**Keep edits** decides what **Stop** does with changes made during Play: on (the
default) they stay in the level; off, they are discarded and the level returns to
what it was when Play started. **Auto-restart** restarts from the spawn after a
terminal state (fall or timeout) so a run can be watched continuously.

**Undo / Redo** (`Ctrl+Z`, `Ctrl+Shift+Z` or `Ctrl+Y`) cover every level edit, including
add, delete, duplicate, paste, level settings and variants; edits to the same
object within about half a second, such as a drag, form one step. History holds the
last 300 steps for the page session and is separate from the mesh-modeling undo
described below. **Ctrl+C / Ctrl+V** copy and paste objects, and **Ctrl+D**
duplicates.

## Generate a course and check it

**File / Generate course…** makes up to eight candidates and shows a plan of each: gravity courses with the kinds of
section you choose, coin courses, or harder versions of the open level (unsaved edits included). Each is then measured
in the background; you can open one before that ends. The same seed and settings give the same course. **Save level**
keeps an opened one in `levels/generated/`, which Git ignores because a harder version of an import holds game data.

**Can it be finished?** searches the open level and variant for a route to the star, for about 30 s. The Route tab
shows the result and the route opens in the route viewer, where **Run from here** hands you control at any frame. In the scene,
red marks the hardest section and orange the tightest jump. If no route is found, red marks where the best
attempt stopped; that is not proof that the level is impossible.

**Course sections**, in the inspector of a generated gravity course, makes one section anew: choose it in the list or
select one of its objects, then its new kind and difficulty. The other sections keep their shape and your edits, and
Undo brings the old section back in one step. Edits inside the replaced section are lost
([the rules](PROCEDURAL.md#regenerate-one-section-toolsregenerate_sectionpy)). Check the course again afterwards.

The difficulty is an upper bound from simulated, imperfect players:
[how it is measured](PROCEDURAL.md#measured-difficulty-toolscourse_difficultypy). Stars that need coins
are measured by collecting the nearest ones first; stars that appear after another event are not measured. Both need the compiled library and NumPy, and run in a separate process
([`tools/editor_courses.py`](../tools/editor_courses.py)) with a quarter of the processor's threads,
answering JSON lines (`generate`, `measure`, `section`). They use `tools/`, which the SDK archive does not include.

## Join stages of several games

**File / Join stages…** makes one course out of stages of Mario 64, Mario 64 DS, Sunshine and Galaxy 1 and 2, in
the order you list them. The course is written to `levels/joined/NAME_original.json` and opens at once, to edit and
Play like any level. The command line does the same:

```powershell
python tools/join_stages.py --output levels/joined/mix_original.json sm64_ccm_slide_original.json sms_rico_ex1_original.json:main twisty_trials_original.json:spinning_spinning --body 3
```

- **Character**: one body runs the whole course, with the physics of the stage it is taken from.
- **Links**: where a stage's star was, a launch star (Galaxy body: spin on it) or a warp (the others) leads to the next
  stage. The star of the last stage ends the course.
- **Kept**: collision, moving parts, enemies, hazards, coins, switches, water and gravity fields. Each stage's names and
  signals are told apart (`s1_`, `s2_`…), its gravity stays inside it, and falling ends the run at its own depth.
- **Left out**, and named in the Console after joining: items and DS enemies the body cannot meet, FLUDD without the
  Sunshine body, floors that slide by themselves, chasing clones, waypoints and a mission's own clock speed.

Joined courses hold game data, so Git ignores `levels/joined/`. Nothing shows that a course can be finished: a shaft
made for one game's wall jump may be too high for another's. Moved to its place in a course, a stage alone and the same
stage joined to an empty one gave equal runs; with another stage's collision present, contacts at an edge can resolve
differently, so a route recorded in the original level may drift.

### Stages saved by the level editor

The [level editor](https://github.com/PedroM2626/mario-level-editor) changes the stages of these games with their own
objects. What you **Save** there shows in the dialog under **From the level editor**; choosing one reads it as it was
last saved, and from then on it is a stage like the others. The command line does the same, and prints where the level is:

```powershell
python tools/edited_levels.py --list
python tools/edited_levels.py galaxy/my-stage.json
python tools/edited_levels.py --batch PATH_TO_MLE_RL_BATCH
python tools/mle_eval.py --game galaxy --policy module:factory:arg --trials 16 --output runs/mle_eval
```

The level editor runs on port `8770` by default (side-by-side with Orbit on `8765`), provides a **Send to Orbit** button,
exports newly created rails (`newRails` / `railInsertions`) in Galaxy `stage-data.js`, includes aggregate
`playerPhysics` scales (`gravityScale`, `jumpScale`, `runScale`) which `edited_levels.py` maps onto `player_physics`,
and exposes a pure read-only sim-to-real validation bridge (`/api/eval/*`) consumed by `tools/mle_eval.py` (full
telemetry + virtual controller injection + reset for Galaxy/Nebula and SM64/`sm64coopdx`; read-only position telemetry
for SM64 DS and Sunshine).

The level editor writes the game's own data with the edits in it, and the importers here read that data as they read the
original. So an object moved, added or removed there is moved, added or removed here, with the same limits as any import:

- **Galaxy 1 and 2**: 91 of their 106 stages with a mission list, with the importer's default missions. Not the maps and
  menus with no collision of their own (10), nor five Galaxy 2 stages with ground the reader refuses (WanwanFactory,
  HomeCenter, MarioFaceShip, YosshiHome, StaffRoll). A zone alone is not a level: edit it in its galaxy.
- **Sunshine**: all 108 scenes.
- **Mario 64**: all 45 areas. New objects go into the course's lists; the source is the
  editor's `sm64Source`.
- **Mario 64 DS**: 48 of 52 stages: not the Versus ones and the Thwomp test map. Each star of the stage's data becomes a mission, and is there from
  the start.
- **Named in the dialog after reading**: edited objects these importers do not simulate, and a stage with no star to end
  at (about a quarter of them, unedited). Add a star to it in the level editor to join it.
- **Not carried over**: painting, new models, and lights. (Aggregate character `gravityScale`, `jumpScale`, and `runScale` are mapped onto `player_physics`, though measured jump response structs keep their own per-frame curve unless removed.)

It needs Node.js and the level editor in `mario-level-editor` beside this project or in Downloads; elsewhere, set
`MARIO_LEVEL_EDITOR` to its folder. The levels hold game data, so Git ignores `levels/edited/`.

`tools/build_supreme_challenge.py` stays apart: its level has recorded routes and training runs that depend on it.

## Render styles and view modes

Three independent choices control what you see. None of them changes the
simulation or the physics results.

**Style** (cost of a frame):

| Style | What is drawn | Use |
| --- | --- | --- |
| **Headless** | Nothing. The canvas is skipped entirely | Fastest possible run, like a training worker |
| **Training** | Flat unlit colours, no outlines, shadows or effects, 75 % resolution, 30 fps cap | Watch a run cheaply |
| **Standard** | Lit materials, outlines, gradient sky, simulator effects, basic character animation | The classic editor look |
| **Detailed** | Textures, soft shadows, sky lighting and fog, tone mapping, particles, glow, water, squash-and-stretch animation, shadow-casting avatar | Presentations and debugging by eye |

Choosing Headless during Play switches to **Max** speed and restores the previous speed when you leave it. The Simulation tab
shows frame time, fps and steps per second so the saving can be measured.

**View mode** (what the frame shows): **Shaded**, **Unlit**, **Wireframe**,
**X-ray** (transparent with edges), **Collision** (surfaces coloured by what the
simulator does with them: green floor, yellow slope, orange wall, blue ceiling,
red hazards, violet triggers) and **Normals** (surface orientation as colour).

**Camera**: **Free (orbit)**, **Follow**, **Top-down** and **First person**. During
Play the camera can follow the avatar or its local gravity axis.

**Overlays** (checkable list in the viewport bar): grid, gravity fields, volumes
(invisible walls and death zones), trail of the recent path, ray sensors (distances
read from the native `mrl_raycast`, the same used by training observations) and
render statistics.

The first two styles need nothing but the editor. **Detailed** also works without
downloads: it uses procedural surface detail generated in the browser. The optional
visual pack below only replaces that with image textures.

## Optional detailed-visuals pack

The pack is a set of tileable albedo and normal textures for the level materials, a
sky panorama, a water normal map and a particle atlas. It is generated procedurally
by [`tools/visual_pack.py`](../tools/visual_pack.py) from a seed; nothing is
downloaded and no game art is involved. It is **not** in the repository or the SDK
archive by default and is only read by the Detailed style.

| Resolution | Disk size (measured) | Generation time |
| --- | --- | --- |
| 512 px | about 5 MB | a few seconds |
| 1024 px | about 15 MB | about 25 s |
| 2048 px | about 40 MB | about 80 s |

Create, inspect or delete it from the **Visuals** tab (Build / Remove), or with

```powershell
python tools/visual_pack.py build --resolution 1024
python tools/visual_pack.py status
python tools/visual_pack.py verify
python tools/visual_pack.py remove
```

Files go to `editor/visual_pack/` (ignored by git) with a `manifest.json` that lists
the SHA-256 of every file. `build` and `remove` refuse to touch a directory that has
no manifest. Include it in an SDK archive only on request:
`python tools/package_sdk.py --library ... --output ... --with-detailed-visuals`.
See [SDK packaging](SDK_PACKAGING.md).

## Editing

- Choose a level and a mission/variant in the top selectors.
- Drag the mouse to orbit; use the wheel to zoom. The **Frame** button shows the
  whole level.
- Click an object in the scene or in the list. Double-clicking in the list moves
  the camera closer; the **F** key frames the selected object.
- The right-hand panel edits positions and dimensions in meters, XYZ rotations
  in radians, materials, platform motion and gravity.
- **Move** (key **W** or **G**) shows axes that can be dragged directly in the scene.
  **Rotate** (**E**) shows rotation rings for platforms, meshes, hazards and
  gravity fields. **Scale** (**R**) resizes platforms, hazards and gravity regions
  in meters (rotation and meshes keep their own controls). Press the key again or
  choose **Select** (**Q**) to finish. Enable **Snap** in the toolbar to move in
  fixed steps. Animation pauses during direct editing so the base
  pose can be changed; moving an enemy with the gizmo also moves its patrol.
- The **Hierarchy** groups objects by type with a search box. Each row has an eye
  (hide in the editor only) and a lock (prevent selecting or moving) toggle; these
  are editor preferences and are not written to the level.
- The **+** button adds the chosen type at the camera's point of interest.
  **Duplicate** and **Delete** act on the selected object.
- Open **Object JSON** to edit additional fields, including star requirements,
  patrols, variants and mesh data. With no selection, this panel holds the whole
  document. Unknown fields are preserved.
- **G fields** shows the gravity volumes; **Animation** pauses the platform
  preview. Changing the variant changes `time_scale` and the visibility of
  conditional objects.
- **Volumes** shows auxiliary collisions identified as invisible walls and death
  zones. They are hidden in the normal view and ignored by the overall framing,
  since they can be thousands of meters larger than the course. Their collision
  stays active in the simulator.
- **Save level** or **Ctrl+S** writes atomically to `levels/<file>.json`.
  **Export** downloads a copy and **Open JSON** imports a file. Unsaved changes
  are indicated by the dot on the Save button.

### Water, clones and rewards

With no object selected, the inspector has **Water surfaces**, **Replay clones**
and **Reward settings** panels. They remain open while values change and are
editable during Play (they take effect through live reload). Changes use the normal Save/Export flow.

Water can be added at the view center, translated, resized in X/Z, assigned a
depth or limited to variants. Resizing preserves existing triangles, slopes and
source metadata; it does not replace an imported surface with a rectangle.
New surfaces are horizontal rectangles. Inactive variants hide the water preview.

Replay clones expose delay, radius, damage/kill effect and variants. Their actual
position follows the player's history and appears in Play. These are the
simulator's reference clones, not faithful original-game AI.

Reward controls edit the selected variant's overrides, or level defaults when
there is no variant. They expose waypoint scaling, the idle limit, goal-progress
weight/clamp/mode and novelty cell/bonus/budget/decay. Missing override keys inherit
level defaults. Additional fields and complete removal remain available in JSON.

### Waypoints

Choose **Waypoint** in the selector and click **+** to add a point at the
camera's point of interest. The new point has `radius: 1`, `reward: 0.1`,
`yaw: 0`, `ordered: true`, `spawn` and `respawn` unchecked and `variants: []`.
It can be selected in the scene or the list, moved with **Move** / **G** and
edited in the inspector. The diamond identifies the point and the wireframe
sphere shows its activation region; cyan and orange rings distinguish the start
and checkpoint roles, respectively.

- `position` and `radius` define the position and radius of the activation region.
- `reward` is the floating-point reward and can be zero; `yaw` is edited in
  radians.
- `ordered` inserts the point in the route sequence.
- `spawn` lets it be referenced as a variant start; `respawn` makes the point a
  checkpoint when reached. A waypoint can combine roles.
- `variants` holds the IDs of the variants in which the point is active, as in
  the other entities.

With no object selected, the level inspector offers **Variant start · waypoint**
to fill the current variant's `spawn_waypoint`. The list contains only active
waypoints with `spawn: true`; the empty option removes the reference. If the
variant already has an explicit `spawn`, the choice is disabled, since the core
rejects the ambiguous combination with `spawn_waypoint`. To replace it, explicitly
remove `spawn` from the variant in the level JSON; the editor does not silently
erase that data. The start marker resolves `variant.spawn`, then
`spawn_waypoint` and finally `level.spawn`.

During **Play**, visited waypoints are hidden according to `snapshot.waypoints`
and `next_waypoint` is highlighted. The HUD shows progress among the active
waypoints, the next point, the respawn checkpoint and the death counter.

### Dynamic events and purple/blue coins

`switches` and `breakables` (boxes) appear in the list (SWITCH, BOX) and in the scene, can be added with **+** and edited in the inspector. Collectibles with `spawn` show the rule (trigger, source, `at`, lifetime) in the inspector. A switch or box referenced by `spawn.source` cannot be deleted while it has dependents. Purple coins (`purple_coin`) and blue coins (`blue_coin`) have their own color and are among the types of the **+** selector.

In **Play**, dormant collectibles stay hidden until they appear, and those already collected, expired, activated or broken disappear according to the Rust state. The HUD shows `◈` (purple) and `◇` (blue) when the level contains them, and `TIME LIMIT` when the variant's `max_steps` runs out.

Water bodies are drawn as translucent blue surfaces and a `reward.route` as a yellow polyline; neither is selectable. In **Play**, moving, triggered, tilting and falling meshes are posed from the simulator's `mesh_poses`, collapsed and signal-gated meshes disappear, and poles (cylinders) and hearts (pink spheres) are drawn; outside Play (editing) triggered meshes move from time 0 and all gated states are visible. Active flame jets, fire bars and electric rails use `hazard_segments` from the native state. Replay clones and temporary clouds are drawn with pooled meshes; FLUDD refills appear as blue markers and the HUD shows the tank, swimming and Cloud Mario charges. These are reference visuals, not original game assets.

Imported static meshes appear as triangle geometry. **Box mesh** and **Plane mesh**
in the add menu create editable triangle geometry. The **Mesh modeling** panel
edits local vertex coordinates and face indices, adds/removes vertices and faces,
extrudes a selected triangle along its normal and scales geometry about its local
origin. Green marks the selected vertex; gold marks the selected face. **Alt-click**
a mesh face to select it and its nearest corner, or choose zero-based indices in
the panel. **Undo mesh edit** restores up to eight mesh operations for that object
in the current page session; actor transforms and other level edits have separate
controls and are outside this undo history.

Invalid indices, collapsed edited faces, nonfinite/out-of-range coordinates and
zero-distance extrusion are rejected before committing geometry. Existing
per-face surface labels follow face removal; new faces inherit the first face's
label, and extruded walls inherit the selected face's label. Motion, variants,
actor transforms and unrecognized metadata remain attached to the object.
Operations edit collision triangles; they do not detect self-intersections or
provide UV editing, texturing, rigging or original game models/animations.
Save/Export writes the edited geometry; Play compiles it into native collision, and
mesh edits made during Play go through live reload like any other change. The authored integration check
extrudes/scales a box, reloads JSON and lands the native player on its elevated
face. Fourteen JS tests cover authoring/runtime, including geometry and label
invariants. Native Play, undo, rejection, selection and save/reload were also
checked through the browser on the replacement computer.

Objects inactive in the variant
stay in the list with reduced opacity. Meshes also accept `position`, XYZ
`rotation` and `motion`, using local vertices. A missing position and rotation
equal zero, preserving older files that use vertices directly in world
coordinates. Platforms and meshes can also follow rails in `motion.path`: the
preview uses cumulative distance in meters, `path_speed`, `path_phase`,
`path_offset` and `path_loop`. Without a loop, the trajectory goes back and forth;
with a loop, the end returns to the start without inserting an extra segment.
Rotations or oscillations of the same `motion` are applied after the rail
position. The panel and the gizmo edit the rail offset without rewriting its
points. `motion.kind = "swing"` applies an angular oscillation with `amplitude`
in radians. `surface_velocity` defines conveyor transport in meters per second in
world space; the mesh itself stays still. The **Inspect mesh interior** button
toggles transparency and edges so closed towers can be inspected from outside;
it is a display preference, with no change to the collision data. Meshes use one
vertex/index buffer per object. Edge generation is skipped for meshes above 40
thousand triangles; the textual JSON is only generated when its panel is opened,
to avoid large copies during navigation. The write API accepts documents of up to
256 MB.

The gravity panel distinguishes the attraction center from the region center.
Spherical, box and cylinder regions are shown in wireframe; unlimited fields show
only markers/vectors. Segments show the line between `center` and `end`. For
cylinders, `radius` sets the radius and `half_extents.y` half the height.
Rotation orients the region; inverting the direction flips the uniform field's
arrow. The translation gizmo moves the center, the explicit region and the
segment end together; the numeric fields can edit them separately.

## Playing with the same simulator used for training

**Play** loads the compiled DLL/library from `target/release/` (or
`target/debug/`), creates a native instance and renders its state. Edits are saved
to a temporary file for this preview; the original level is only changed by using
**Save level**. There is no alternative JavaScript physics.

Levels without a `variants` list use the native empty variant ID, displayed as
**Default**. The editor does not add a synthetic variant to the saved document.
The native Sunshine profile also displays air percentage while submerged or
recovering; the indicator disappears at full air above water. Its head test and
remaining limitations are described in [water rules](LEVELS.md#water).

| Control | Action |
| --- | --- |
| W/A/S/D | Movement on the tangent axes used by the simulator |
| Space | Jump; releasing reduces the height |
| Shift | Crouch / the profile's corresponding air action |
| E | Spin; Sunshine spray |
| Q | Sunshine dive |
| X | Sunshine spray/secondary nozzle switch |
| R / F | Sunshine aim up / down |
| Escape or Stop | End the preview |
| F5 / F6 / F10 / F7 / F8 | Play, pause, step, apply edits now, restart |

The camera follows the agent and the visual model aligns with the gravity vector.
Coins, stars and defeated enemies disappear according to the Rust state. The
animation of patrols and thwomps follows the simulator's formulas and the
variant's clock; the native simulator remains the reference for collision, damage
and reward. The editor is an interactive tool at 30 actions per second, separate
from render-free training. The HTTP interface must not be used to measure
throughput: **Max** speed is bounded by one request per batch of up to 64 actions,
not by the simulator, and Headless style only removes the drawing cost.
Live reload needs a library built with `mrl_adopt`
(`cargo build --release`); with an older library the editor still runs and
reloads, but restarts from the spawn point and says so in the Console.

On Windows, a DLL loaded by Play remains loaded after the preview stops. Stop
the server before replacing that same DLL path. Alternatively,
`tools/publish_native.py` publishes a content-addressed library without replacing
the loaded file; existing servers retain their earlier build. Restart the
server to select the new library, and check `MARIO_RL_LIBRARY` if it pins a path.

## Server and files

```powershell
python editor/server.py --port 8766 --levels E:\my-levels
```

As in the Python interface, `MARIO_RL_LIBRARY` can point to a specific
DLL/so/dylib, useful for validating an isolated build without replacing the
library in use.

By default the server listens only on `127.0.0.1`. The write API accepts `.json`
files resolved inside the configured levels folder, rejects directory traversal
and different browser origins, and uses atomic replacement to avoid partially
written files. The server is local and implements no authentication for public
hosting. A single simulation preview session is shared by all tabs that access
the same server instance.

| Endpoint | Use |
| --- | --- |
| `GET /api/levels` | List of files, IDs and names |
| `GET /api/levels/<name>.json` | Full document |
| `PUT /api/levels/<name>.json` | Save a JSON document |
| `POST /api/generate`, `POST /api/measure` | Start making candidates, or checking `{ "level", "variant", "seconds" }`; replaces the previous run |
| `GET` on the same two | Progress: `{ "running", "events", "error" }`; `POST …/stop` ends the run |
| `POST /api/section` | Start remaking a section: `{ "level", "section", "seed", "kind", "difficulty" }`, counted from 0; same `GET` and stop |
| `GET /api/generate/<index>` | The level of one candidate |
| `POST /api/sim/start` | `{ "level": <document>, "variant": "id" }` |
| `POST /api/sim/step` | `{ "actions": [x,z,jump,crouch,spin], "steps": 1 }` |
| `POST /api/sim/reload` | `{ "level": <document>, "variant": "id" }`: swap the running instance for one built from the edited level, carrying progress over (`adopted` reports whether it did) |
| `POST /api/sim/rays` | `{ "rays": [[ox,oy,oz,dx,dy,dz], …], "range": 30 }`: up to 1024 read-only ray distances |
| `POST /api/sim/replay` | `{ "level": <document>, "variant": "id", "actions": [[…], …] }`: start a fresh instance and apply up to 200 000 recorded actions in one request; returns the state, the number of actions applied and the summed reward |
| `POST /api/sim/stop` | End the native instance |
| `GET /api/visual` | Status of the optional visual pack |
| `POST /api/visual/build` | `{ "resolution": 512 }` runs the generator in the background |
| `POST /api/visual/remove` | Delete the pack (only a directory that has a manifest) |

The included courses are authored approximations identified by `provenance`,
with debugging materials and entities. The preview does not reproduce the games'
original art nor guarantee visual or physical fidelity to any title.

## Recording and level configuration

During Play, **Record** starts a trajectory at the current state. **End recording** or **Stop** retains it; **Export route** downloads JSONL with an initial state and one action/state pair per completed native step. A new recording replaces the previous in-memory recording. Starting a new Play session clears it. Stopping leaves the export available. A recording begun midway through an episode is a partial trajectory; state JSON is not an exact checkpoint.

`python tools/render_video.py --level levels/twisty_trials_original.json --variant spinning_spinning --record path/to/route.jsonl --seconds 90 --output runs/route.mp4` renders those stored states without replaying physics.

### The camera of Super Mario Galaxy

`mario_rl.galaxy_camera.GalaxyCamera` places the camera of a video the way the game does: call it once per control with
`env.state(0)` and draw with `env.render_from(eye, target, up, fov=fov)`. Give it a line-of-sight function
(`env.raycast`) and it comes in front of walls.

- Where the real game was recorded, it looks the way the game's camera looked at that place.
  `tools/galaxy_camera.py` measures this from traces of `tools/dolphin_telemetry.py`. Distance, lens and height come
  from the stage's camera list if one of its cameras looks the same way (64% of the places of Sweet Sweet, 11% of
  Center). The other places use an assumed 15 m and 45 degrees, because the traces do not hold the camera's distance.
- Elsewhere it is an approximation of the game's follow camera: 3 to 12 m away and 10 to 30 degrees above.
- Jumps do not move the view up until Mario leaves the middle of the picture, as in the game.

`render_from` also draws light beams at their real width and see-through. `render` and the images the policies see are
unchanged. The measurements come from the game: keep them out of the repository.

The level inspector includes JSON panels for `reward`, `water`, `clones`, `fludd` and `cloud`. **Apply** changes the loaded document and marks it unsaved; native validation runs on Play or the CLI validate command; Save preserves the edited JSON, including work in progress. Cloud Flowers and FLUDD refill markers can be added with **+**. The editor preserves unrecognized source/provenance fields.

In Play, meshes the simulator reports in `hidden_meshes` (assembly parts that are asleep or have vanished) are hidden. Runtime visibility, effect cleanup and immutable route recording have Node tests (`node --test tests/editor_runtime.test.mjs`). The HTTP server explicitly serves `.mjs` with a JavaScript MIME type on Windows.

## Replaying a recorded route

**Load route** (or dropping a `.jsonl` file on the viewport) opens the **Route** tab in
the dock. Two layouts are accepted: files from **Export route**, which start with a
`start` record naming the level and variant, and evaluation logs written by the
training scripts (`{"action", "reward", "state"}` per line, no start record). A file
that is malformed, mixes action lengths or has states without a three-number
`position` is rejected with the line number, and the previous route stays loaded.

The route is drawn as a gold polyline and its recorded states are shown in the
viewport as they were stored: character pose, collected items, moving platforms,
effects and the HUD all follow the recording, with no physics running, so it is a
faithful view of what happened. The tab has a scrubber, play/pause, single-frame
steps, 0.25×-16× speed, loop, the action and reward of the current frame, and a
summary (length, path in meters, total reward, final stars/coins/deaths, outcome).
If the recorded variant exists in the loaded level the editor selects it; a
different level, or a variant that differs from the selected one, is reported as a
warning. Hierarchy and inspector edits keep working while a route is displayed.

**Run from here** takes control at the current frame. The server starts the level and
re-applies every recorded action up to that frame in a single request
(`/api/sim/replay`), then the editor opens the live session **paused**; press
Resume (F6) to take over with the keyboard, edit with live reload, or Step one
action at a time. The tab reports whether re-simulation reproduced the recording:

- "matches" when the position at that frame differs by less than 2 cm (a route
  recorded in this editor on the same level and variant reproduces exactly: the test
  route differed by 0.0000 m);
- a drift distance when the level, variant or seed was different, which is also useful
  as a determinism check;
- a warning if the episode ended earlier than in the recording.

Limits: the editor simulates with seed 0, so a route recorded with another seed or
from a state that was not a level start (a partial recording begun midway through an
episode) will drift. Evaluation logs have no start record, so frame 0 is the state
after the first action. Routes are not checkpoints: the recorded states are
displayed, never loaded back into the simulator. Recording and replay are separate
modes; opening a route while a simulation runs stops that simulation first.

## Training and route inspection

Open **Training → Open log** to view a Sunshine `log.jsonl` or procedural `history.json`.
The browser reads the selected file locally. For a running job, choose a file at server startup
and click **Follow run**. Only the configured file's recent numeric metrics and phase are exposed.
The panel checks every five seconds while visible. **Pause updates** stops polling.

```powershell
.venv\Scripts\python.exe editor\server.py --training-log runs\review_1212\rico_ex1\log.jsonl
```

The charts use separate vertical scales. **Nearest goal** and **Highest landing** include
training starts from restored states. **Spawn wins** counts successes from the entrance.
A frozen policy evaluation on the unchanged level remains the completion check.

Under **Route**, load a JSONL trajectory and use **Events** to jump to a pickup, hit, death
or finish. **Time in area** sums time across all visits to each 1 m³ world cell at 30 Hz.
**Speed** uses the recorded velocity or estimates distance per step. Red represents the
longest dwell time or speeds of at least 15 m/s. Neither overlay modifies simulation state.
