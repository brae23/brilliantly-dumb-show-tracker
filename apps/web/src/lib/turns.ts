import { safeYoutubeUrl } from './sanitize';
import type { SpeakerTurn } from './types';

export interface FormattedTurn {
  speaker: string;
  isUnresolved: boolean;
  start: number;
  end: number;
  text: string;
}

export interface SpeakerBlock {
  kind: 'speaker';
  speaker: string;
  isUnresolved: boolean;
  start: number;
  end: number;
  text: string;
}

export interface MultipleSpeakersBlock {
  kind: 'multiple';
  start: number;
  end: number;
  text: string;
  subTurns: FormattedTurn[];
}

export type DialogueBlock = SpeakerBlock | MultipleSpeakersBlock;

export interface DialogueView {
  isMultiSpeaker: boolean;
  otherSpeakerCount: number;
  blocks: DialogueBlock[];
}

export interface DialogueGroupingOptions {
  minPingPongTurns?: number;
  maxShortWords?: number;
  maxShortDurationSec?: number;
}

const DEFAULT_OPTIONS: Required<DialogueGroupingOptions> = {
  minPingPongTurns: 3,
  maxShortWords: 12,
  maxShortDurationSec: 4.0,
};

export function formatTurnSpeaker(raw: string | null | undefined): {
  label: string;
  isUnresolved: boolean;
} {
  const cleaned = (raw || '').trim();
  const upper = cleaned.toUpperCase();
  if (!cleaned || upper === 'UNKNOWN' || upper.startsWith('SPEAKER_')) {
    return { label: 'Other', isUnresolved: true };
  }
  return { label: cleaned, isUnresolved: false };
}

export function buildTurnYoutubeUrl(
  chunkYoutubeUrl: string | null | undefined,
  startSeconds: number
): string | null {
  const validated = safeYoutubeUrl(chunkYoutubeUrl);
  if (!validated) return null;
  try {
    const parsed = new URL(validated);
    parsed.searchParams.set('t', `${Math.max(0, Math.floor(startSeconds))}s`);
    return parsed.toString();
  } catch {
    return null;
  }
}

function countWords(text: string): number {
  const trimmed = text.trim();
  return trimmed ? trimmed.split(/\s+/).length : 0;
}

function isShortTurn(
  turn: SpeakerTurn,
  opts: Required<DialogueGroupingOptions>
): boolean {
  const words = countWords(turn.text);
  const duration = Math.max(0, turn.end - turn.start);
  if (words <= opts.maxShortWords) return true;
  return duration <= opts.maxShortDurationSec && words <= 20;
}

/**
 * Deterministically transform raw merged turns into renderable dialogue blocks:
 * - Single-speaker chunks return `isMultiSpeaker: false` (render plain paragraph).
 * - Multi-speaker chunks preserve named turns (mapping SPEAKER_XX/UNKNOWN -> "Other").
 * - Runs of >= minPingPongTurns consecutive short turns across >= 2 distinct speakers
 *   collapse into a single expandable "Multiple speakers" block.
 */
export function buildDialogueView(
  turns: SpeakerTurn[] | null | undefined,
  options: DialogueGroupingOptions = {}
): DialogueView {
  const opts = { ...DEFAULT_OPTIONS, ...options };
  const valid = (turns || []).filter((t) => t && typeof t.text === 'string' && t.text.trim().length > 0);

  if (valid.length <= 1) {
    return { isMultiSpeaker: false, otherSpeakerCount: 0, blocks: [] };
  }

  const distinctRawSpeakers = new Set(
    valid.map((t) => (t.speaker || 'UNKNOWN').trim().toLowerCase())
  );
  if (distinctRawSpeakers.size <= 1) {
    return { isMultiSpeaker: false, otherSpeakerCount: 0, blocks: [] };
  }

  const blocks: DialogueBlock[] = [];
  let i = 0;

  while (i < valid.length) {
    if (isShortTurn(valid[i], opts)) {
      let j = i;
      const runSpeakers = new Set<string>();
      while (j < valid.length && isShortTurn(valid[j], opts)) {
        runSpeakers.add((valid[j].speaker || 'UNKNOWN').trim().toLowerCase());
        j += 1;
      }

      if (j - i >= opts.minPingPongTurns && runSpeakers.size >= 2) {
        const slice = valid.slice(i, j);
        const subTurns: FormattedTurn[] = slice.map((t) => {
          const { label, isUnresolved } = formatTurnSpeaker(t.speaker);
          return {
            speaker: label,
            isUnresolved,
            start: t.start,
            end: t.end,
            text: t.text.trim(),
          };
        });
        blocks.push({
          kind: 'multiple',
          start: slice[0].start,
          end: slice[slice.length - 1].end,
          text: subTurns.map((t) => t.text).join(' '),
          subTurns,
        });
        i = j;
        continue;
      }
    }

    const current = valid[i];
    const { label, isUnresolved } = formatTurnSpeaker(current.speaker);
    blocks.push({
      kind: 'speaker',
      speaker: label,
      isUnresolved,
      start: current.start,
      end: current.end,
      text: current.text.trim(),
    });
    i += 1;
  }

  return {
    isMultiSpeaker: true,
    otherSpeakerCount: Math.max(1, distinctRawSpeakers.size - 1),
    blocks,
  };
}
