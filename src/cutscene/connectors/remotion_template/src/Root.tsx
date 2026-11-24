// One composition per rendition of the edit. Sizes, frame rate and length come from edit.json.
import React from 'react';
import {Composition} from 'remotion';
import {Edit, edit} from './Edit';

export const RemotionRoot: React.FC = () => {
	return (
		<>
			{edit.compositions.map((c) => (
				<Composition
					key={c.id}
					id={c.id}
					component={Edit}
					durationInFrames={edit.durationInFrames}
					fps={edit.fps}
					width={c.width}
					height={c.height}
					defaultProps={{composition: c.id}}
				/>
			))}
		</>
	);
};
