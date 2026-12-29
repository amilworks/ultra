/** Which checks fail for a reason that is known: `{ name, where, says, why, isLate }`. `where` is a
 * part of the place, and `says` a part of the message. A check that waits in vain is `isLate`. An
 * entry goes with its reason. */
const KNOWN = [];

export const knownAt = (name, where) =>
  KNOWN.find((one) => one.name === name && where.includes(one.where));
