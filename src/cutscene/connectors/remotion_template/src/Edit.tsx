// The edit, drawn from src/edit.json. cutscene writes edit.json from an edl/1 edit list.
//
// Every time is in frames of the composition. Every position and size is in pixels of the
// rendition. cutscene computed the frame map, the crops, the transition weights and the
// overlay boxes, so this file only draws them:
//
// - a Sequence per storyline segment: OffthreadVideo pieces for a clip (startFrom, endAt and
//   playbackRate), Img for a still, a card component for a card;
// - dissolves and spins as opacity, rotation, scale and blur on the two segments around a cut;
// - dips as a layer of color over the picture;
// - looks as an SVG filter (color matrix, curves, blur) and a vignette layer;
// - cutaways, images, text overlays and captions on top;
// - music, voice, ambience and sound effects as Audio.
//
// Edit edit.json and the studio shows the change. To change the edit itself, change the
// edl/1 file and export again: cutscene's edit list is the source, and this project is an output.
import React, {useEffect, useState} from 'react';
import {
	AbsoluteFill,
	Audio,
	IFrame,
	Img,
	OffthreadVideo,
	Sequence,
	cancelRender,
	continueRender,
	delayRender,
	staticFile,
	useCurrentFrame,
} from 'remotion';
import data from './edit.json';

export type Rect = [number, number, number, number];

export type Picture = {
	src: string;
	sourceWidth: number;
	sourceHeight: number;
	crop: Rect | null;
	crops: Rect[] | null;
};

export type Piece = {
	from: number;
	durationInFrames: number;
	startFrom: number;
	endAt: number;
	playbackRate: number;
};

type SegmentBase = {
	id: string;
	from: number;
	durationInFrames: number;
	head: number;
	tail: number;
	look: string | null;
};

export type ClipSegment = SegmentBase &
	Picture & {kind: 'clip'; pieces: Piece[]; volume: number; muted: boolean};

export type StillSegment = SegmentBase & Picture & {kind: 'still'};

export type CardSegment = SegmentBase & {
	kind: 'card';
	ground: string;
	ink: string;
	text: string;
	sub: string;
	textPx: number;
	subPx: number;
	gapPx: number;
	font: string | null;
	html: string | null;
};

export type Segment = ClipSegment | StillSegment | CardSegment;

export type SpinSide = {angle: number; blurPx: number; zoom: number};

export type BlendFrame = {alpha: number; out: SpinSide | null; in: SpinSide | null};

export type Blend = {
	kind: 'dissolve' | 'spin';
	from: string;
	into: string;
	startFrame: number;
	cutFrame: number;
	endFrame: number;
	frames: BlendFrame[];
};

export type Dip = {startFrame: number; endFrame: number; color: string; amounts: number[]};

export type Run = {text: string; em: boolean};

export type Plate = {color: string; opacity: number; padX: number; padY: number; radius: number};

export type TextStyle = {
	font: string | null;
	fontPx: number;
	lineHeight: number;
	ink: string;
	accent: string;
	outlinePx: number;
	outlineColor: string;
	plate: Plate | null;
	shadow: boolean;
};

type Placed = {
	from: number;
	durationInFrames: number;
	x: number;
	y: number;
	w: number;
	h: number;
	opacity: number;
	fadeIn: number;
	fadeOut: number;
};

export type ImageOverlay = Placed & {kind: 'image'; src: string};

export type ClipOverlay = Placed &
	Picture & {
		kind: 'clip';
		startFrom: number;
		playbackRate: number;
		volume: number;
		muted: boolean;
		look: string | null;
	};

export type TextOverlay = Placed & {
	kind: 'text';
	lines: Run[][];
	align: 'left' | 'center' | 'right';
	middle: boolean;
	style: TextStyle;
};

export type Overlay = ImageOverlay | ClipOverlay | TextOverlay;

export type Cue = {from: number; durationInFrames: number; lines: Run[][]};

export type Captions = {
	burnIn: boolean;
	centerX: number;
	centerY: number;
	boxWidth: number;
	style: TextStyle;
	cues: Cue[];
};

export type MasterCanvas = {width: number; height: number; scale: number; dx: number; dy: number};

export type CompositionData = {
	id: string;
	rendition: string;
	width: number;
	height: number;
	canvas: MasterCanvas;
	segments: Segment[];
	blends: Blend[];
	dips: Dip[];
	overlays: Overlay[];
	captions: Captions | null;
};

export type Look = {
	id: string;
	filter: boolean;
	matrix: number[] | null;
	tables: {r: number[]; g: number[]; b: number[]} | null;
	blurPx: number;
	vignette: {cx: number; cy: number; stops: number[]} | null;
};

export type AudioTrack = {
	src: string;
	from: number;
	durationInFrames: number;
	startFrom: number;
	volume: number;
	fadeIn: number;
	fadeOut: number;
	loop: boolean;
};

export type FontFile = {family: string; src: string};

export type EditData = {
	format: string;
	title: string;
	fps: number;
	fpsRational: string;
	durationInFrames: number;
	width: number;
	height: number;
	background: string;
	looks: Look[];
	fonts: FontFile[];
	audio: AudioTrack[];
	compositions: CompositionData[];
};

export const edit = data as unknown as EditData;

const looksById: Record<string, Look> = Object.fromEntries(edit.looks.map((l) => [l.id, l]));

const cropAt = (pic: Picture, frame: number): Rect => {
	if (pic.crops && pic.crops.length > 0) {
		return pic.crops[Math.min(Math.max(frame, 0), pic.crops.length - 1)];
	}
	return pic.crop ?? [0, 0, pic.sourceWidth, pic.sourceHeight];
};

// The source picture scaled and moved so that the crop fills a box of width by height.
const placeStyle = (pic: Picture, crop: Rect, width: number, height: number): React.CSSProperties => {
	const [x, y, w, h] = crop;
	const sx = width / w;
	const sy = height / h;
	return {
		position: 'absolute',
		left: -x * sx,
		top: -y * sy,
		width: pic.sourceWidth * sx,
		height: pic.sourceHeight * sy,
		maxWidth: 'none',
		objectFit: 'fill',
	};
};

// The fade weight cutscene's renderer uses: whole frames, never quite 0 inside the span.
const fadeAt = (local: number, duration: number, fadeIn: number, fadeOut: number): number => {
	let a = 1;
	if (fadeIn > 0) {
		a = Math.min(a, (local + 1) / (fadeIn + 1));
	}
	if (fadeOut > 0) {
		a = Math.min(a, (duration - local) / (fadeOut + 1));
	}
	return Math.max(Math.min(a, 1), 0);
};

const useFonts = (): void => {
	const [handle] = useState(() => (edit.fonts.length > 0 ? delayRender('Loading fonts') : null));
	useEffect(() => {
		if (handle === null) {
			return;
		}
		Promise.all(
			edit.fonts.map((f) =>
				new FontFace(f.family, `url(${staticFile(f.src)})`).load().then((face) => {
					// FontFaceSet.add is in every browser Remotion runs; some TypeScript DOM libraries leave it out.
					(document.fonts as unknown as {add: (font: FontFace) => void}).add(face);
				}),
			),
		)
			.then(() => continueRender(handle))
			.catch((err) => cancelRender(err));
	}, [handle]);
};

const LookDefs: React.FC = () => {
	return (
		<svg width={0} height={0} style={{position: 'absolute'}} aria-hidden>
			<defs>
				{edit.looks
					.filter((l) => l.filter)
					.map((l) => (
						<filter
							key={l.id}
							id={`look-${l.id}`}
							colorInterpolationFilters="sRGB"
							x="0%"
							y="0%"
							width="100%"
							height="100%"
						>
							{l.matrix ? <feColorMatrix type="matrix" values={l.matrix.join(' ')} /> : null}
							{l.tables ? (
								<feComponentTransfer>
									<feFuncR type="table" tableValues={l.tables.r.join(' ')} />
									<feFuncG type="table" tableValues={l.tables.g.join(' ')} />
									<feFuncB type="table" tableValues={l.tables.b.join(' ')} />
								</feComponentTransfer>
							) : null}
							{l.blurPx > 0 ? <feGaussianBlur stdDeviation={l.blurPx} /> : null}
						</filter>
					))}
			</defs>
		</svg>
	);
};

// A graded box: the look's filter on the picture, then its vignette over it.
const Graded: React.FC<{look: string | null; width: number; height: number; children: React.ReactNode}> = ({
	look,
	width,
	height,
	children,
}) => {
	const l = look ? looksById[look] : undefined;
	const v = l?.vignette ?? null;
	let vignette: React.ReactNode = null;
	if (v) {
		const radius = Math.hypot(width / 2, height / 2);
		const stops = v.stops
			.map((g, i) => {
				const level = Math.round(g * 255);
				return `rgb(${level},${level},${level}) ${((100 * i) / (v.stops.length - 1)).toFixed(3)}%`;
			})
			.join(', ');
		vignette = (
			<AbsoluteFill
				style={{
					background: `radial-gradient(circle ${radius}px at ${v.cx * width}px ${v.cy * height}px, ${stops}, rgb(0,0,0) 100%)`,
					mixBlendMode: 'multiply',
				}}
			/>
		);
	}
	return (
		<AbsoluteFill style={{overflow: 'hidden', isolation: 'isolate'}}>
			<AbsoluteFill style={{overflow: 'hidden', filter: l?.filter ? `url(#look-${l.id})` : undefined}}>
				{children}
			</AbsoluteFill>
			{vignette}
		</AbsoluteFill>
	);
};

// Opacity, rotation, scale and blur of a segment at a frame, from the blends it takes part in.
const blendStyle = (comp: CompositionData, id: string, frame: number): React.CSSProperties | null => {
	let opacity = 1;
	const transforms: string[] = [];
	let blur = 0;
	for (const b of comp.blends) {
		if (frame < b.startFrame || frame >= b.endFrame) {
			continue;
		}
		const f = b.frames[frame - b.startFrame];
		let side: SpinSide | null = null;
		if (b.into === id) {
			side = f.in;
			opacity *= f.alpha;
		} else if (b.from === id) {
			side = f.out;
		} else {
			continue;
		}
		if (side === null) {
			return null;
		}
		if (side.angle !== 0 || side.zoom !== 1) {
			transforms.push(`rotate(${side.angle}deg) scale(${side.zoom})`);
		}
		blur = Math.max(blur, side.blurPx);
	}
	return {
		opacity,
		transform: transforms.length > 0 ? transforms.join(' ') : undefined,
		filter: blur > 0 ? `blur(${blur}px)` : undefined,
	};
};

const ClipView: React.FC<{seg: ClipSegment; width: number; height: number}> = ({seg, width, height}) => {
	const frame = useCurrentFrame();
	const style = placeStyle(seg, cropAt(seg, frame), width, height);
	return (
		<>
			{seg.pieces.map((p, i) => (
				<Sequence key={i} from={p.from} durationInFrames={p.durationInFrames} layout="none">
					<OffthreadVideo
						src={staticFile(seg.src)}
						startFrom={p.startFrom}
						endAt={p.endAt}
						playbackRate={p.playbackRate}
						muted={seg.muted}
						volume={seg.volume}
						style={style}
					/>
				</Sequence>
			))}
		</>
	);
};

const StillView: React.FC<{seg: StillSegment; width: number; height: number}> = ({seg, width, height}) => {
	const frame = useCurrentFrame();
	return <Img src={staticFile(seg.src)} style={placeStyle(seg, cropAt(seg, frame), width, height)} />;
};

const fontFamily = (font: string | null): string =>
	font ? `"${font}", sans-serif` : 'sans-serif';

// A master-sized box placed on the rendition the way cutscene places graphics.
const OnCanvas: React.FC<{canvas: MasterCanvas; children: React.ReactNode}> = ({canvas, children}) => (
	<div
		style={{
			position: 'absolute',
			left: 0,
			top: 0,
			width: canvas.width,
			height: canvas.height,
			transformOrigin: '0 0',
			transform: `translate(${canvas.dx}px, ${canvas.dy}px) scale(${canvas.scale})`,
		}}
	>
		{children}
	</div>
);

const CardView: React.FC<{seg: CardSegment; canvas: MasterCanvas}> = ({seg, canvas}) => {
	return (
		<AbsoluteFill style={{backgroundColor: seg.ground}}>
			<OnCanvas canvas={canvas}>
				{seg.html ? (
					<IFrame
						src={staticFile(seg.html)}
						style={{width: canvas.width, height: canvas.height, border: 0, background: 'transparent'}}
					/>
				) : (
					<div
						style={{
							width: '100%',
							height: '100%',
							display: 'flex',
							flexDirection: 'column',
							alignItems: 'center',
							justifyContent: 'center',
							color: seg.ink,
							fontFamily: fontFamily(seg.font),
							textAlign: 'center',
							lineHeight: 1.2,
						}}
					>
						{seg.text ? <div style={{maxWidth: '80%', fontSize: seg.textPx}}>{seg.text}</div> : null}
						{seg.sub ? (
							<div style={{maxWidth: '80%', fontSize: seg.subPx, marginTop: seg.text ? seg.gapPx : 0}}>
								{seg.sub}
							</div>
						) : null}
					</div>
				)}
			</OnCanvas>
		</AbsoluteFill>
	);
};

const SegmentView: React.FC<{comp: CompositionData; seg: Segment}> = ({comp, seg}) => {
	const local = useCurrentFrame();
	const frame = local + seg.from - seg.head;
	const style = blendStyle(comp, seg.id, frame);
	if (style === null) {
		return null;
	}
	let body: React.ReactNode;
	if (seg.kind === 'clip') {
		body = <ClipView seg={seg} width={comp.width} height={comp.height} />;
	} else if (seg.kind === 'still') {
		body = <StillView seg={seg} width={comp.width} height={comp.height} />;
	} else {
		body = <CardView seg={seg} canvas={comp.canvas} />;
	}
	return (
		<AbsoluteFill style={{...style, overflow: 'hidden'}}>
			<Graded look={seg.look} width={comp.width} height={comp.height}>
				{body}
			</Graded>
		</AbsoluteFill>
	);
};

const DipView: React.FC<{dip: Dip}> = ({dip}) => {
	const local = useCurrentFrame();
	const amount = dip.amounts[Math.min(Math.max(local, 0), dip.amounts.length - 1)];
	return <AbsoluteFill style={{backgroundColor: dip.color, opacity: amount}} />;
};

const hexToRgba = (hex: string, opacity: number): string => {
	const r = parseInt(hex.slice(1, 3), 16);
	const g = parseInt(hex.slice(3, 5), 16);
	const b = parseInt(hex.slice(5, 7), 16);
	return `rgba(${r},${g},${b},${opacity})`;
};

const TextBlock: React.FC<{lines: Run[][]; style: TextStyle; align: 'left' | 'center' | 'right'}> = ({
	lines,
	style,
	align,
}) => {
	const shadow = style.shadow
		? `0 ${0.04 * style.fontPx}px ${0.1 * style.fontPx}px rgba(0,0,0,0.6)`
		: undefined;
	return (
		<div
			style={{
				display: 'inline-block',
				fontFamily: fontFamily(style.font),
				fontSize: style.fontPx,
				lineHeight: style.lineHeight,
				color: style.ink,
				textAlign: align,
				whiteSpace: 'pre',
				textShadow: shadow,
				WebkitTextStroke: style.outlinePx > 0 ? `${style.outlinePx}px ${style.outlineColor}` : undefined,
				paintOrder: 'stroke fill',
				backgroundColor: style.plate ? hexToRgba(style.plate.color, style.plate.opacity) : undefined,
				padding: style.plate ? `${style.plate.padY}px ${style.plate.padX}px` : undefined,
				borderRadius: style.plate ? style.plate.radius : undefined,
			}}
		>
			{lines.map((runs, i) => (
				<div key={i}>
					{runs.map((r, j) => (
						<span key={j} style={r.em ? {color: style.accent} : undefined}>
							{r.text}
						</span>
					))}
				</div>
			))}
		</div>
	);
};

const OverlayView: React.FC<{comp: CompositionData; overlay: Overlay}> = ({comp, overlay}) => {
	const local = useCurrentFrame();
	const opacity = overlay.opacity * fadeAt(local, overlay.durationInFrames, overlay.fadeIn, overlay.fadeOut);
	const box: React.CSSProperties = {
		position: 'absolute',
		left: overlay.x,
		top: overlay.y,
		width: overlay.w,
		height: overlay.h,
		opacity,
	};
	if (overlay.kind === 'image') {
		return <Img src={staticFile(overlay.src)} style={{...box, objectFit: 'fill'}} />;
	}
	if (overlay.kind === 'clip') {
		return (
			<div style={{...box, overflow: 'hidden'}}>
				<Graded look={overlay.look} width={overlay.w} height={overlay.h}>
					<OffthreadVideo
						src={staticFile(overlay.src)}
						startFrom={overlay.startFrom}
						playbackRate={overlay.playbackRate}
						muted={overlay.muted}
						volume={overlay.volume}
						style={placeStyle(overlay, cropAt(overlay, local), overlay.w, overlay.h)}
					/>
				</Graded>
			</div>
		);
	}
	return (
		<div
			style={{
				...box,
				height: overlay.middle ? overlay.h : undefined,
				display: 'flex',
				flexDirection: 'column',
				justifyContent: overlay.middle ? 'center' : 'flex-start',
				alignItems: overlay.align === 'left' ? 'flex-start' : overlay.align === 'right' ? 'flex-end' : 'center',
			}}
		>
			<TextBlock lines={overlay.lines} style={overlay.style} align={overlay.align} />
		</div>
	);
};

const CaptionView: React.FC<{captions: Captions; cue: Cue}> = ({captions, cue}) => (
	<div
		style={{
			position: 'absolute',
			left: captions.centerX - captions.boxWidth / 2,
			top: captions.centerY,
			width: captions.boxWidth,
			display: 'flex',
			justifyContent: 'center',
			transform: 'translateY(-50%)',
		}}
	>
		<TextBlock lines={cue.lines} style={captions.style} align="center" />
	</div>
);

const volumeAt = (a: AudioTrack, frame: number): number => {
	let v = a.volume;
	if (a.fadeIn > 0) {
		v *= Math.min(1, Math.max(0, frame / a.fadeIn));
	}
	if (a.fadeOut > 0) {
		v *= Math.min(1, Math.max(0, (a.durationInFrames - frame) / a.fadeOut));
	}
	return v;
};

export const Edit: React.FC<{composition: string}> = ({composition}) => {
	useFonts();
	const comp = edit.compositions.find((c) => c.id === composition) ?? edit.compositions[0];
	const cutaways = comp.overlays.filter((o) => o.kind === 'clip');
	const graphics = comp.overlays.filter((o) => o.kind !== 'clip');
	return (
		<AbsoluteFill style={{backgroundColor: edit.background, overflow: 'hidden'}}>
			<LookDefs />
			{comp.segments.map((seg) => (
				<Sequence
					key={seg.id}
					name={seg.id}
					from={seg.from - seg.head}
					durationInFrames={seg.head + seg.durationInFrames + seg.tail}
				>
					<SegmentView comp={comp} seg={seg} />
				</Sequence>
			))}
			{comp.dips.map((dip, i) => (
				<Sequence key={`dip-${i}`} name="dip" from={dip.startFrame} durationInFrames={dip.endFrame - dip.startFrame}>
					<DipView dip={dip} />
				</Sequence>
			))}
			{[...cutaways, ...graphics].map((o, i) => (
				<Sequence key={`overlay-${i}`} name={o.kind} from={o.from} durationInFrames={o.durationInFrames}>
					<OverlayView comp={comp} overlay={o} />
				</Sequence>
			))}
			{comp.captions && comp.captions.burnIn
				? comp.captions.cues.map((cue, i) => (
						<Sequence key={`cue-${i}`} name="caption" from={cue.from} durationInFrames={cue.durationInFrames}>
							<CaptionView captions={comp.captions as Captions} cue={cue} />
						</Sequence>
					))
				: null}
			{edit.audio.map((a, i) => (
				<Sequence key={`audio-${i}`} name="audio" from={a.from} durationInFrames={a.durationInFrames} layout="none">
					<Audio src={staticFile(a.src)} startFrom={a.startFrom} loop={a.loop} volume={(f) => volumeAt(a, f)} />
				</Sequence>
			))}
		</AbsoluteFill>
	);
};
