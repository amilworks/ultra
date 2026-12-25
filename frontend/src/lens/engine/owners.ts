/**
 * Which data worker takes care of which chunk.
 *
 * Blocks of the same chunk go to the same worker, so that only one worker fetches, decodes
 * and keeps it. New chunks go to the workers in turn. Those of one picture are asked for one
 * after the other, so every worker gets the same amount of work, and the memory of all of
 * them fills evenly. With a hash, the busiest worker has a quarter more to do than the
 * others at best, and most pictures wait for the busiest one.
 */

/** Longer ago, the worker has forgotten the chunk as well. */
const REMEMBERED = 1 << 14;

export class Owners {
  private readonly owners = new Map<number, number>();
  private next = 0;

  constructor(private readonly workers: number) {}

  /** The worker for the chunk with this number. */
  of(chunk: number): number {
    const owner = this.owners.get(chunk) ?? this.next++ % this.workers;
    // To the end of the map, which begins with what nobody has asked for in a long time.
    this.owners.delete(chunk);
    this.owners.set(chunk, owner);
    if (this.owners.size > REMEMBERED) {
      const [oldest] = this.owners.keys();
      this.owners.delete(oldest);
    }
    return owner;
  }
}
