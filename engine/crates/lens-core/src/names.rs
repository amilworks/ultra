//! What the names of channels say about them.
//!
//! Many files name their channels, but give them no colours. Some of these names are colours,
//! because a program calls a channel after its look-up table, and others say that light went
//! through the sample. Only a whole name counts, but a few phrases for this light count wherever
//! they stand. A dye or a wavelength has no colour of its own: people paint it as they like.

use crate::{
    color::{PURE_COLORS, Rgb},
    source::ChannelInfo,
};

/// Names that are colours.
const COLORS: [(&str, Rgb); 10] = [
    ("red", Rgb([255, 0, 0])),
    ("green", Rgb([0, 255, 0])),
    ("blue", Rgb([0, 0, 255])),
    ("cyan", Rgb([0, 255, 255])),
    ("magenta", Rgb([255, 0, 255])),
    ("yellow", Rgb([255, 255, 0])),
    ("gray", Rgb::WHITE),
    ("grays", Rgb::WHITE),
    ("grey", Rgb::WHITE),
    ("white", Rgb::WHITE),
];

/// The words that names of transmitted light are made of, and whether one of them is enough.
const TRANSMITTED: [(&str, bool); 34] = [
    ("bf", true),
    ("bright", true),
    ("ch", false),
    ("channel", false),
    ("contrast", false),
    ("detector", false),
    ("diascopic", true),
    ("dic", true),
    ("digital", false),
    ("esid", true),
    ("field", false),
    ("halogen", false),
    ("hoffman", true),
    ("illumination", false),
    ("image", false),
    ("imc", false),
    ("ir", false),
    ("lamp", false),
    ("led", false),
    ("light", false),
    ("nomarski", true),
    ("oblique", true),
    ("ph", true),
    ("phase", true),
    ("plasdic", true),
    ("pmt", false),
    ("pol", false),
    ("td", true),
    ("tl", true),
    ("tpmt", true),
    ("trans", true),
    ("transmission", true),
    ("varel", true),
    ("whitelight", true),
];

/// These say it wherever they stand in a name, as in "Brightfield CP" or "Digital Phase
/// Contrast". No stain is called after them.
const PHRASES: [&str; 7] = [
    "brightfield",
    "gradientcontrast",
    "interferencecontrast",
    "modulationcontrast",
    "phasecontrast",
    "reliefcontrast",
    "transmitted",
];

/// Short names that say it only if they are written like this: the detector for transmitted light
/// in older microscopes of Zeiss, and phase contrast. CHD4 and PHC1 are proteins.
const WRITTEN_SO: [&str; 2] = ["ChD", "PhC"];

/// A longer name is a sentence, or somebody means harm.
const LONGEST: usize = 64;

/// Whether nothing speaks against three channels being the red, green and blue of a picture.
///
/// No writer says so. They have no names, or one name for all three that is no colour, or their
/// names are only numbers or those of the three colours, and the file gives them no other colours.
#[must_use]
pub fn are_red_green_and_blue(channels: &[ChannelInfo]) -> bool {
    let have_one_name = channels.windows(2).all(|pair| pair[0].name == pair[1].name);
    let fits = |(channel, color): (&ChannelInfo, Rgb)| {
        let name = name_of(channel);
        let is_shared = have_one_name && table_of(name).is_none();
        (is_shared || part_of(name) == Some(color) || is_numbered(name))
            && channel.color.is_none_or(|own| own == color)
    };
    channels.len() == PURE_COLORS.len() && channels.iter().zip(PURE_COLORS).all(fits)
}

/// The part of a colour picture that a name stands for: "Red", or only "R".
fn part_of(name: &str) -> Option<Rgb> {
    let is_part = |(letter, color): &(&str, Rgb)| {
        without_channel(name).eq_ignore_ascii_case(letter) || plain_color(name) == Some(*color)
    };
    ["r", "g", "b"].into_iter().zip(PURE_COLORS).find(is_part).map(|(_, color)| color)
}

fn name_of(channel: &ChannelInfo) -> &str {
    channel.name.as_deref().unwrap_or_default()
}

/// How many channels have a name like this.
fn how_many(channels: &[ChannelInfo], is_it: impl Fn(&str) -> bool) -> usize {
    channels.iter().filter(|channel| is_it(name_of(channel))).count()
}

/// "Red" for "Red channel" and for "Channel Red".
fn without_channel(name: &str) -> &str {
    const WORD: &str = "channel";
    let name = name.trim();
    let is_word = |part: Option<&str>| part.is_some_and(|part| part.eq_ignore_ascii_case(WORD));
    let behind = name.len().saturating_sub(WORD.len());
    if is_word(name.get(behind..)) {
        name[..behind].trim_end()
    } else if is_word(name.get(..WORD.len())) {
        name[WORD.len()..].trim_start()
    } else {
        name
    }
}

/// Whether a name only counts, as "Channel 0" and "Channel:0:2" do, or is empty. Large numbers
/// are wavelengths.
fn is_numbered(name: &str) -> bool {
    let name = name.to_ascii_lowercase();
    let words = ["channel", "band", "image", "ch", "c"];
    let rest = words.iter().find_map(|word| name.strip_prefix(word));
    let mut numbers = rest.unwrap_or(&name).split([' ', ':', '_', '-', '#']);
    numbers.all(|number| number.is_empty() || number.parse::<u8>().is_ok())
}

/// The colours that channels get from their names if the file gives them none.
///
/// Gray is the look-up table of many a stain. If several channels have it and are not taken for
/// light, it tells nothing about any of them, and they would look the same.
pub(crate) fn colors_of(channels: &[ChannelInfo]) -> Vec<Option<Rgb>> {
    // "R" alone says nothing, but beside one "G" and one "B" it does.
    let is_named_once = |color| how_many(channels, |name| part_of(name) == Some(color)) == 1;
    let are_parts = PURE_COLORS.into_iter().all(is_named_once);
    let are_many = how_many(channels, is_only_gray) > 1;
    let color = |(channel, is_light): (&ChannelInfo, bool)| {
        let name = name_of(channel);
        let part = part_of(name).filter(|_| are_parts);
        let says_something = is_light || !(are_many && is_only_gray(name));
        part.or_else(|| color_of(name).filter(|_| says_something))
    };
    channels.iter().zip(are_transmitted(channels)).map(color).collect()
}

/// The colour that this name alone says.
fn color_of(name: &str) -> Option<Rgb> {
    table_of(name).or_else(|| says_light(name).then_some(Rgb::WHITE))
}

/// The look-up table that a channel is named after.
///
/// The reader of Leica's files puts the method and the filter behind it, as in
/// "Green--FLUO--GFP".
fn table_of(name: &str) -> Option<Rgb> {
    plain_color(name.split("--").next().unwrap_or(name))
}

/// Which channels show light that went through the sample. It is bright where nothing is, and
/// hides every other channel.
///
/// Gray or white as the whole name counts, too. It is the look-up table that Leica's microscopes
/// use for this light, and often the only thing that is known of it. If more is known, "TL-"
/// stands before every method that uses it. A scan may record this light again beside each stain,
/// but if there are more grays than stains, some of them are stains themselves.
pub(crate) fn are_transmitted(channels: &[ChannelInfo]) -> Vec<bool> {
    let grays = how_many(channels, is_only_gray);
    let stains = how_many(channels, |name| !is_only_gray(name) && !says_light(name));
    let may_be = grays == 1 || grays <= stains;
    let is_light =
        |name: &str| says_light(name) || (may_be && plain_color(name) == Some(Rgb::WHITE));
    channels.iter().map(|channel| is_light(name_of(channel))).collect()
}

/// Whether a name says that a channel is shown in gray or white, but not that this is light which
/// went through the sample.
fn is_only_gray(name: &str) -> bool {
    table_of(name) == Some(Rgb::WHITE) && !says_light(name)
}

/// Whether a name says that light went through the sample.
fn says_light(name: &str) -> bool {
    let is_method_with_light = |part: &str| part.starts_with("TL-");
    name.split("--").any(is_word_for_light) || name.split("--").skip(1).any(is_method_with_light)
}

fn plain_color(name: &str) -> Option<Rgb> {
    let name = without_channel(name);
    COLORS.iter().find(|(color, _)| name.eq_ignore_ascii_case(color)).map(|&(_, color)| color)
}

fn is_word_for_light(name: &str) -> bool {
    if name.len() > LONGEST {
        return false;
    }
    let words = words_of(name);
    // With a small p and a large H it is a marker of dividing cells, or how acid something is.
    let may_be = !name.contains("pH") && !is_stain(name);
    PHRASES.iter().any(|phrase| words.contains(phrase)) || may_be && is_made_of_words(&words, false)
}

/// Whether "Ph" with a number is a stain. PH3 marks dividing cells, and with a wavelength it is
/// phalloidin. Phase contrast has rings with the numbers 1 to 3, but to show its third ring with
/// the other channels does less harm than to leave out a stain. With a magnification it is the
/// ring of an objective.
fn is_stain(name: &str) -> bool {
    let name = name.to_ascii_lowercase();
    let is_digit = |c: char| c.is_ascii_digit();
    let has_large_number = |behind: &str| {
        let behind = behind.trim_start_matches([' ', '-', '_']);
        let number = behind.split(|c| !is_digit(c)).next().unwrap_or_default();
        number.parse::<u32>().is_ok_and(|number| number > 2)
    };
    name.split("ph").skip(1).any(has_large_number)
        && !name.split(|c: char| !c.is_ascii_alphanumeric()).any(is_magnification)
}

/// Whether this is a number with an x behind it, as in "100X".
fn is_magnification(part: &str) -> bool {
    let number = part.strip_suffix(['x', 'X']);
    number.is_some_and(|number| number.ends_with(|c: char| c.is_ascii_digit()))
}

/// The words of a name in one piece and in small letters, without what only counts: numbers,
/// magnifications such as "100X", and tracks such as "T1".
fn words_of(name: &str) -> String {
    let is_digit = |c: char| c.is_ascii_digit();
    let parts = name.split(|c: char| c.is_ascii() && !c.is_ascii_alphanumeric());
    let words = parts.map(|part| {
        let number = if is_magnification(part) { &part[..part.len() - 1] } else { part };
        let word = number.trim_matches(is_digit);
        let is_track = word.eq_ignore_ascii_case("t") && word.len() < part.len();
        if is_track {
            ""
        } else if WRITTEN_SO.contains(&word) {
            "tl"
        } else {
            word
        }
    });
    words.collect::<String>().to_ascii_lowercase()
}

/// Whether a text is one word for transmitted light after the other.
fn is_made_of_words(text: &str, is_enough: bool) -> bool {
    let goes_on = |&(word, alone): &(&str, bool)| {
        text.strip_prefix(word).is_some_and(|rest| is_made_of_words(rest, is_enough || alone))
    };
    if text.is_empty() { is_enough } else { TRANSMITTED.iter().any(goes_on) }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn channels(names: &str) -> Vec<ChannelInfo> {
        let named = |name: &str| ChannelInfo {
            name: Some(name.to_owned()).filter(|name| !name.is_empty()),
            ..ChannelInfo::default()
        };
        names.split('|').map(named).collect()
    }

    /// Whether the only channel, which has this name, shows light.
    fn is_transmitted(name: &str) -> bool {
        are_transmitted(&channels(name)) == [true]
    }

    #[test]
    fn a_colour_picture_has_no_names_or_numbers_or_those_of_its_colours() {
        for names in [
            "||",
            "0|1|2",
            "Channel 0|Channel 1|Channel 2",
            "Channel:0:0|Channel:0:1|Channel:0:2",
            "Channel-0|Channel-1|Channel-2",
            "C1|ch_002|CH #3",
            "Band 1|Band 2|Band 3",
            "Image 1|Image 2|Image 3",
            "R|g|B",
            "red|Green|BLUE",
            "|Channel 2|blue",
            "Red channel|green Channel|BLUE CHANNEL",
            "Channel R|channel G|ChannelB",
            "Brightfield|Brightfield|Brightfield",
        ] {
            assert!(are_red_green_and_blue(&channels(names)), "{names}");
        }
        for names in [
            "|",
            "|||",
            "DAPI|GFP|TRITC",
            "Channel 0|GFP|Channel 2",
            "GFP|GFP|Channel 2",
            "Blue|Green|Red",
            "Blue channel|Green channel|Red channel",
            "Red|Green|Gray",
            // Three stains with the same look-up table.
            "Gray|Gray|Gray",
            "Red|Red|Red",
            "Gray--FLUO--CY5|Gray--FLUO--CY5|Gray--FLUO--CY5",
            "Red--FLUO--Y3|Green--FLUO--GFP|Blue--FLUO--A4",
            "c-Fos|c-Jun|c-Myc",
            "561|488|405",
            "Ch561|Ch488|Ch405",
            "é channel|channel é|channe",
        ] {
            assert!(!are_red_green_and_blue(&channels(names)), "{names}");
        }
    }

    #[test]
    fn a_colour_picture_has_no_other_colours_in_the_file() {
        let mut picture = channels("||");
        picture[1].color = Some(Rgb([0, 255, 0]));
        assert!(are_red_green_and_blue(&picture));
        for other in [[0, 254, 0], [255, 0, 0], [255; 3]] {
            picture[1].color = Some(Rgb(other));
            assert!(!are_red_green_and_blue(&picture), "{other:?}");
        }
    }

    #[test]
    fn the_name_of_a_plain_colour_gives_it() {
        for (names, color) in [
            ("Red|red|RED| Red |Red channel|Channel Red", [255, 0, 0]),
            ("Green|Green--FLUO--GFP", [0, 255, 0]),
            ("Blue|Blue--FLUO--A4", [0, 0, 255]),
            ("Cyan", [0, 255, 255]),
            ("Magenta", [255, 0, 255]),
            ("Yellow", [255, 255, 0]),
            ("Gray|grey|Grays|White|Gray--FLUO--CY5|Gray--TL-BF--EMP_BF", [255; 3]),
            // It has no colour, and light is white.
            ("Brightfield|T-PMT|Fire--TL-BF--EMP_BF|Fire--TL-IMC", [255; 3]),
        ] {
            for name in names.split('|') {
                assert_eq!(color_of(name), Some(Rgb(color)), "{name:?}");
            }
        }
        // To choose a colour for these would be guessing.
        let others = "|R|DAPI|EGFP|FITC|mCherry|Hoechst 33342|Cy5|Alexa 488|561|Far red|Red 2|\
                      Reddish|GFP--Green|Orange|#ff0000|Channel 0|PMT 1";
        for name in others.split('|') {
            assert_eq!(color_of(name), None, "{name:?}");
        }
    }

    #[test]
    fn a_name_says_whether_light_went_through_the_sample() {
        let light = "BF|bf|Bright|Bright_1|Bright_20X|Brightfield|Bright field|BRIGHT-FIELD 1|\
                     10x BF|BF (20x/0.8)|TL|TL 20X|TL-BF|TL Brightfield|TL DIC|TL Phase|TL PMT|\
                     TD|TD1|DIC|DIC 40x|DIC-T1|T-PMT|TPMT|T PMT-T1|Trans|Trans PMT|PMT Trans|\
                     Transmitted|Transmitted Light|transmitted_light_2|TransmittedLight|\
                     Transmission|ESID|ESID-T2|Phase|Phase Contrast|PhaseContrast|phase-2|\
                     Ph|PH|Ph1|PH 2|1BF|Ph3 40x|Gray--TL-BF--EMP_BF|Gray--TL-IMC--EMP_BF|\
                     Gray--TL-POL|Gray|grey|Grays|White|Gray channel";
        for name in light.split('|') {
            assert!(is_transmitted(name), "{name:?}");
        }
        let others = "| |1|T1|100X|PMT|PMT 1|Light 1|Field 3|Contrast|Phosphatase|Phalloidin|\
                      Transferrin|trans-Golgi|tdTomato|tdT|tdT-1|TDP-43|TLR4|TL1A|BFP|Dicer|\
                      pH|pH 1|pH3|pHrodo|PHH3|PH3| PH3 |ph 3|Ph-3|PH3 1|PH3-488|PH3 (488)|\
                      02-PH3|T1 PH3|Ph488|PH-647|PH_594|G1 phase|Brightness|\
                      Bright red|GFP bright|DAPI|H33342|Channel 0|561|Red|Light gray|\
                      Gray--FLUO--CY5|TL-1A--FLUO--GFP|BF é|é";
        for name in others.split('|') {
            assert!(!is_transmitted(name), "{name:?}");
        }
    }

    /// The words are those of the programs that come with microscopes, and of the people who name
    /// channels in them.
    #[test]
    fn light_through_the_sample_is_known_by_the_names_that_microscopes_give_it() {
        for (program, names) in [
            (
                "Zeiss",
                "T-PMT|T-PMT-T1|T-PMT1-T2|ChD|ChD-T1|ESID-T1|Bright_1|TL Brightfield|TL DIC|\
                 TL Phase Contrast|TL Lamp|TL LED|PlasDIC|TL PlasDIC|VAREL|Varel contrast|\
                 Oblique|TL Oblique|Phase Gradient Contrast|Hoffman Modulation Contrast",
            ),
            (
                "Leica",
                "PMT Trans|TL-BF|TL-DIC|TL-PH|TL-IMC|TL-POL|Gray--TL-BF--EMP_BF|Gray--TL-IMC|\
                 Transmitted light detector|Integrated Modulation Contrast",
            ),
            ("Nikon", "TD|TD1|DIC|Ph|Phase|TRANS|Diascopic|Brightfield"),
            ("Evident", "TD1|DIC-TD1|Relief contrast|Transmission|PH|Bright field"),
            ("Andor", "Transmitted|BF-TL|TL-Brightfield"),
            (
                "Micro-Manager",
                "White light|WhiteLight|white_light|WhiteLight_1|PhC|IR-DIC|Transmitted_LED|\
                 BF_LED|TL Halogen|Brightfield_Cam1|BF image|DIC channel|ch00_BF|BF_ch01|\
                 Ch1 BF|Nomarski|Differential Interference Contrast",
            ),
            (
                "Revvity",
                "Digital Phase Contrast|Digital Phase|Brightfield CP|Brightfield High|\
                 Brightfield Low",
            ),
            ("Molecular Devices", "TL-20|TL10|TL 25|TRANS DIC|Trans-BF|Transmitted Light 10x"),
            ("others", "High Contrast Bright Field|Color Bright Field|Oblique illumination"),
        ] {
            for name in names.split('|') {
                assert!(is_transmitted(name), "{program}: {name:?}");
            }
        }
    }

    #[test]
    fn lasers_dyes_and_proteins_are_not_taken_for_light_through_the_sample() {
        for (what, names) in [
            (
                "light that is not there without a sample",
                "White light laser|WhiteLight Laser 488|WLL|WLL 561|LED|LED 488|Lamp 488|Halogen|\
                 Laser 640|HeNe633|DPSS 561|Diode 405|LightSheet|Darkfield|Dark field|DF|\
                 Polarized light|Interference reflection|Oblique plane GFP",
            ),
            (
                "dyes",
                "DiA|DiI|DiO|DiD|DiR|Coomassie Brilliant Blue|Brilliant Violet 421|Light Green|\
                 Bright yellow|Bodipy|Hoechst|MitoTracker|SiR-actin|TdTomato",
            ),
            (
                "proteins and cells",
                "Dia|DIA1|mDia1|DIAPH1|CHD|Chd|CHD1|CHD4|Chd7|CHD-T1|DPC4|PHC1|Phc1|PHC2|PGC1|\
                 5hmC|HMC|TLN1|TLR9|LAMP1|Lamp1|LEDGF|POL2|Pol II|POLR2A|POLE3|IMC|Imc1|\
                 Interferon|IFN gamma|Kappa light chain|Neurofilament light|Transgelin|\
                 Transducin|CBF|CBFB|BFP2|DICER1|IRBP|IRF3|ChR2|ChAT|TdT|White matter",
            ),
            (
                "words that say nothing",
                "Image|Image 1|Channel 1|Ch1|ch00|Detector 2|Digital|Gradient|Relief|RC|PC|IR|\
                 Illumination|Modulation|Contrast agent|Field potential|S phase|M-phase|\
                 Phase separated|low pH|High|Low|Camera|LED channel|IMC image",
            ),
        ] {
            for name in names.split('|') {
                assert!(!is_transmitted(name), "{what}: {name:?}");
            }
        }
    }

    #[test]
    fn gray_is_light_if_no_more_channels_are_named_after_it_than_stains() {
        for (names, light) in [
            ("Gray|Green|Red", &[true, false, false][..]),
            ("Gray|Green|Gray|Red", &[true, false, true, false]),
            ("Gray|Green|Gray--FLUO--CY5|Red", &[true, false, false, false]),
            ("Gray|Gray|Green", &[false; 3]),
            ("Gray|White", &[false; 2]),
            ("Gray|Gray--FLUO--CY5", &[false; 2]),
            // One is said to be light, so only one gray is left.
            ("Gray|Gray--TL-BF--EMP_BF", &[true; 2]),
            // Light is no stain.
            ("BF|Gray|Gray", &[true, false, false]),
        ] {
            assert_eq!(are_transmitted(&channels(names)), light, "{names}");
        }
    }

    #[test]
    fn a_name_without_an_end_is_only_a_name() {
        let longest = "TL".repeat(LONGEST / 2);
        assert!(is_transmitted(&longest));
        assert!(!is_transmitted(&(longest + "1")));
        for part in ["TL", "TL ", "trans", "-", "--", "1", "é"] {
            let name = part.repeat(1 << 20);
            assert!(!is_transmitted(&name) && color_of(&name).is_none(), "{part:?}");
        }
    }
}
