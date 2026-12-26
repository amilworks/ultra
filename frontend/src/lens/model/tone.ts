/** What the group "Contrast" sets for a channel, and which channels of several files can have it in
 * common, so that what is brighter in a file looks brighter. */
import { canBeMask } from "./mask";
import { nameInFile, type LensFile } from "./source";
import type { ChannelLook, Edit } from "./state";

/** The colour is part of it if the file has a single channel. Several are told apart by their
 * colours, which are chosen in another group. */
export type Tone = Omit<ChannelLook, "color"> & Partial<Pick<ChannelLook, "color">>;

export const toneOf = ({ opened }: LensFile, { color, ...tone }: ChannelLook): Tone =>
  opened.info.channels.length === 1 ? { ...tone, color } : tone;

/** Names the kind of each channel. Channels of one kind belong together, whatever file they are in:
 * they have the same name, or none and the same place among those without one. And their values can
 * be compared: they have the same unit or, where the files name none, the same type, and 0 is white
 * in both or in neither. The three colours of a picture are what they are, whatever it calls
 * them. */
export const kindsOf = ({ opened, isRgb }: LensFile): string[] => {
  const { info, dataType } = opened;
  const names = info.channels.map((channel) => (isRgb ? "" : (nameInFile(channel) ?? "")));
  return info.channels.map(({ unit, invert }, channel) => {
    const isSame = (name: string) => name.toLowerCase() === names[channel].toLowerCase();
    const place = names.slice(0, channel).filter(isSame).length;
    return JSON.stringify([isRgb, names[channel].toLowerCase(), place, unit ?? dataType, invert]);
  });
};

/** Gives each channel the tone of its kind, if there is one. Marks belong to a contrast as well. */
export const withTones =
  ({ tones, hasMarks }: { tones: ReadonlyMap<string, Tone>; hasMarks: boolean }): Edit =>
  (state, file) => {
    const kinds = kindsOf(file);
    const channels = state.channels.map((look, channel) => {
      const tone = tones.get(kinds[channel]);
      if (!tone) return look;
      const isMask = tone.isMask && canBeMask(file, channel);
      // In a plate it counts as chosen, so that it does not grow with the wells.
      return { ...look, ...toneOf(file, { ...look, ...tone, isMask }), isChosen: true };
    });
    return { ...state, channels, hasMarks };
  };
