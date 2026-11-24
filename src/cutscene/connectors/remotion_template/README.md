# A Remotion project written by cutscene

cutscene wrote this folder from an edit list in its `edl/1` format. The edit list is the source; this project is an output that draws the same cut in Remotion, so you can preview it, change it in code, or render it with Remotion's tools.

## Run it

You need Node.js 20 or later.

```
npm ci
npx remotion studio
```

`npm ci` installs the exact versions in `package-lock.json`. The studio opens the edit in a browser. To make a file:

```
npx remotion render src/index.ts <composition> out.mp4
```

There is one composition per rendition of the edit (`npx remotion compositions` lists them). A rendition id with an underscore becomes a composition id with a hyphen.

## What is where

| File | What it holds |
|---|---|
| `src/edit.json` | The edit in frames and pixels: one composition per rendition, each segment's frames, the source frames each clip plays, crops, transition weights, overlay boxes, caption lines, looks and audio. cutscene writes it. |
| `src/Edit.tsx` | The components that draw `edit.json`. |
| `src/Root.tsx` | One `Composition` per rendition. |
| `src/index.ts` | The entry point. |
| `public/` | Symbolic links to the folders that hold the source footage, audio, images and fonts, and a filled HTML page for each card template. The links point at the original folders, so the project takes almost no disk space. |

Every number in `edit.json` comes from cutscene's time model: a segment starts on the same frame as in cutscene's render, a clip shows the same source frames, and a crop is the same rectangle. `export.json`, beside this folder, lists what was kept exactly, what was drawn in a nearby form (speed ramps as constant-speed pieces, looks as fitted SVG color filters, text drawn by the browser) and what was dropped (the voice processing chain, ducking, the loudness target).

## Notes

- Moving the project to another machine breaks the links in `public/`. Replace each link with a folder of the same name that holds the files `edit.json` names from it, or export again on that machine.
- When Remotion renders, it copies each source it reads into a temporary folder, so a render of long camera originals needs free disk equal to their size.
- Remotion is free for individuals, for-profit organizations with up to 3 employees, non-profits and evaluation; any other organization needs a company license (remotion.dev/license). The version is pinned in `package.json`.
- To change the cut, change the `edl/1` file and export again. An export with `overwrite` replaces the files cutscene wrote and leaves `node_modules` in place.
