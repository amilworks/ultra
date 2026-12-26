/** A plate of wells. Each well has one or more fields, and these are the pictures.
 * `engine/docs/wire.md`, section 1 */

/** One of the times that the plate was under the microscope. */
export interface Acquisition {
  id: string;
  name?: string;
}

export interface Field {
  /** Its path in the store: that of the well, and a name of its own. */
  path: string;
  /** The `id` of the acquisition. */
  acquisition?: string;
}

/** As the server describes it. */
export interface Plate {
  name?: string;
  /** The names at the edges, from the first to the last. */
  rows: string[];
  columns: string[];
  /** The paths of the wells that hold a picture, row by row: `A/3`. */
  wells: string[];
  acquisitions?: Acquisition[];
  /** The fields of the open well. */
  fields: Field[];
}

// --- Names ---

/** The path of the well that a field is in. */
export const wellOf = (field: string): string => field.split("/", 2).join("/");

/** What a field is called in its well. */
const nameIn = (field: string): string => field.slice(wellOf(field).length + 1);

/** The field with the same name in another well. */
export const inWell = (well: string, field: string): string => `${well}/${nameIn(field)}`;

/** What a well is called: `A3`, or `1/2` where that would not say which of the two is the row. */
export const wellName = (well: string): string => {
  const [row, column] = well.split("/");
  return /^\p{L}+$/u.test(row) && /^\d+$/.test(column) ? `${row}${column}` : well;
};

/** `b3`, `B 3`, `B/3` and `B03` are the same. */
const plain = (name: string): string =>
  name
    .trim()
    .toUpperCase()
    .replace(/[\s/]+/g, " ")
    .replace(/(?<=\p{L}) ?0*(?=\d)/gu, "");

/** The well that somebody means who types this. */
export const wellTyped = ({ wells }: Plate, typed: string): string | undefined =>
  wells.find((well) => plain(wellName(well)) === plain(typed));

const acquisitionName = ({ acquisitions = [] }: Plate, id: string): string => {
  const number = acquisitions.findIndex((one) => one.id === id);
  return acquisitions[number]?.name || `Acquisition ${number < 0 ? id : number + 1}`;
};

/** The acquisitions that the open well has fields of, with their names. */
export const acquisitionsIn = (plate: Plate): { id: string; name: string }[] => {
  const ids = new Set(plate.fields.map(({ acquisition = "" }) => acquisition));
  return [...ids].map((id) => ({ id, name: acquisitionName(plate, id) }));
};

/** Which field of the open well it is: `A3`, `A3, field 2` or, if the well was taken several times,
 * `A3, Before, field 2`. */
export const placeName = (plate: Plate, path: string): string => {
  const { acquisition = "", number } = wishOf(plate, path);
  return [
    wellName(wellOf(path)),
    acquisitionsIn(plate).length > 1 && acquisitionName(plate, acquisition),
    fieldsWith(plate, path).length > 1 && `field ${number + 1}`,
  ]
    .filter(Boolean)
    .join(", ");
};

/** What is said after a key has gone to another well, or to another field of the open one. */
export const wellSpoken = (path: string): string => `Well ${wellName(wellOf(path))}`;
export const fieldSpoken = (plate: Plate, open: string, path: string): string => {
  const names = fieldsWith(plate, open).map((field) => nameIn(field.path));
  return `Field ${names.indexOf(nameIn(path)) + 1} of ${names.length}`;
};

/** What is said of a picture that cannot be opened, beside the one that is open instead: `Well A2`,
 * or `A3, field 2` if both are in the same well. */
export const refusedName = (plate: Plate, path: string): string =>
  plate.fields.some((field) => field.path === path)
    ? placeName(plate, path)
    : wellSpoken(path);

// --- The fields of a well ---

/** The fields that were taken together with one of them. */
export const fieldsWith = ({ fields }: Plate, path: string): Field[] => {
  const acquisition = fields.find((field) => field.path === path)?.acquisition;
  return fields.filter((field) => field.acquisition === acquisition);
};

/** Which field somebody wants to see in every well. Its path does not say so: if one is missing in
 * a well, many writers give its name to the next one. */
export interface Wish {
  acquisition?: string;
  /** Its place among the fields of this acquisition. */
  number: number;
}

export const wishOf = (plate: Plate, path: string): Wish => {
  const fields = fieldsWith(plate, path);
  const number = fields.findIndex((field) => field.path === path);
  return { acquisition: fields[number]?.acquisition, number };
};

/** The field of the open well that comes closest to it. It is one of another acquisition only if
 * there is none of the same. */
export const fieldFor = ({ fields }: Plate, { acquisition, number }: Wish): string | undefined => {
  const own = fields.filter((field) => field.acquisition === acquisition);
  return (own[number] ?? own[0] ?? fields[0])?.path;
};

// --- The way from one to the next ---

/** The next or the previous of these, without those that cannot be opened. */
export const beside = (
  paths: string[],
  path: string,
  step: 1 | -1,
  lost: ReadonlySet<string>,
): string | null => {
  let next = paths.indexOf(path) + step;
  while (lost.has(paths[next])) next += step;
  return paths[next] ?? null;
};

/** The same field in the next or in the previous well that holds a picture. */
export const wellBeside = (
  { wells }: Plate,
  path: string,
  step: 1 | -1,
  lost: ReadonlySet<string>,
): string | null => {
  const paths = wells.map((well) => inWell(well, path));
  return beside(paths, path, step, lost);
};

/** The next or the previous field of the same acquisition. `path` may be one of a well whose own
 * fields are not known yet. */
export const fieldBeside = (
  plate: Plate,
  open: string,
  path: string,
  step: 1 | -1,
  lost: ReadonlySet<string>,
): string | null => {
  const well = wellOf(path);
  const paths = fieldsWith(plate, open).map((field) => inWell(well, field.path));
  return beside(paths, paths.includes(path) ? path : inWell(well, open), step, lost);
};

/** The next well with a picture in one direction: so many rows down and columns to the right. */
export const wellToward = (
  { rows, columns, wells }: Plate,
  well: string,
  [down, right]: readonly [number, number],
): string | null => {
  const [row, column] = well.split("/");
  let [y, x] = [rows.indexOf(row) + down, columns.indexOf(column) + right];
  while (rows[y] !== undefined && columns[x] !== undefined) {
    const next = `${rows[y]}/${columns[x]}`;
    if (wells.includes(next)) return next;
    y += down;
    x += right;
  }
  return null;
};

/** The first or the last well with a picture in the row of this one. */
export const wellAtEnd = ({ wells }: Plate, well: string, end: "first" | "last"): string => {
  const row = wells.filter((other) => other.split("/")[0] === well.split("/")[0]);
  return (end === "first" ? row[0] : row[row.length - 1]) ?? well;
};
