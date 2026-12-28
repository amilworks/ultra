# What the platform asks of a picture

Before the engine, Ultra drew images in several places: in Python, in Go, on a canvas and
in three.js. Each had learned some rules the hard way, and they did not always agree. This
is the list of those rules. For each it says what the engine does and which tests show it.

- **kept**: the platform's rule, unchanged.
- **decided**: the paths of the platform disagreed, or were wrong. The engine has one answer.
- **elsewhere**: true, but not the business of a renderer.

Tests cite the numbers. `cargo xtask check-contract` fails if a test cites a number that is
not here, or if a test named here does not exist.

## Samples

| | Rule | The engine | Tests |
|---|---|---|---|
| C1 | A sample is read by the type its file declares, never by a guess | **decided.** 8 and 16-bit integers, booleans and 16 and 32-bit floats stay exact. Wider types become 32-bit floats, wider labels 32-bit integers, and the interface says so. Complex numbers are refused | `the_declared_type_decides_what_bytes_mean`, `signed_samples_keep_their_sign`, `what_is_not_understood_is_named` |
| C2 | Bytes in the other order are turned around exactly once | **kept.** The reader does it for stores, NIfTI and FreeSurfer files. What the server decodes or computes, such as a TIFF or a coarser level, it sends little-endian | `bytes_are_turned_around_in_every_sample` |
| C3 | x runs fastest, then y, then z | **kept.** A file with another order is turned when it is read | `columns_may_be_stored_before_rows`, `transposes_add_up` |
| C4 | Where the fields of a NIfTI header are | **elsewhere.** The control plane reads the header (`lens_nifti.go`, and `lens_mgh.go` for FreeSurfer) and has tests against files that nibabel wrote | |
| C15 | A value that is not a number is not a value | **decided.** It is missing: left out of averages, extremes, histograms and windows, transparent in a volume, a colour of its own in a slice, "no value" as text. It never becomes 0 or the smallest value | `missing_floats_have_no_value`, `a_place_without_a_value_has_a_colour_of_its_own`, `values_that_are_not_numbers_are_not_counted`, `an_average_needs_a_value_for_half_of_its_weight`, `missing_samples_are_transparent` |
| C16 | A code that means "no data" is not tissue | **decided.** Nothing knew of it before. It is missing, as above, and among labels too. A code that the file's type cannot hold is that of no sample. The part of a chunk beyond the picture does not exist at all | `the_code_for_no_data_is_missing`, `samples_without_a_value_are_marked`, `a_label_below_0_can_stand_for_no_data`, `wide_labels_are_missing_by_the_number_in_the_file`, `a_code_that_the_type_cannot_hold_is_that_of_no_sample` |
| C17 | Data that did not load must not look like data | **decided.** Not loaded, failed, and stored nowhere are three different things in the report. A channel of which nothing is there, because it is on its way or lost, is left out and does not hide the others | `what_cannot_load_is_reported_and_the_rest_arrives`, `places_without_data_in_the_file_are_counted`, `a_chunk_that_cannot_be_read_leaves_no_picture`, `a_lost_channel_never_hides_the_others`, `a_channel_of_which_nothing_has_arrived_is_as_if_it_were_switched_off` |

## From a sample to a brightness

| | Rule | The engine | Tests |
|---|---|---|---|
| C5 | `physical = slope · code + intercept`. A slope of 0 means no scaling | **kept** | `rescale_matches_the_nifti_cases`, `unusable_scales_are_refused` |
| C6 | A value shown as text is the stored sample, computed in 64 bits | **kept.** It comes from the finest level, whatever is on the screen, and is written with as many digits as it needs | `values_are_read_out_exactly` |
| C7 | A window is two physical values | **decided.** Never a text, never codes, never at least 1 wide. Data from 0 to 3e-7 can be windowed like any other | `windows_are_computed_on_codes`, `tiny_and_empty_windows_still_work` |
| C8 | The window acts on codes, so that a large intercept does not erase it | **kept** | `a_large_intercept_does_not_erase_the_window`, `narrow_windows_on_large_values_stay_exact` |
| C9 | The higher physical value is the brighter one, also with a negative slope | **kept.** The previews of the control plane had it wrong | `higher_physical_values_are_brighter_whatever_the_slope`, `negative_slopes_turn_the_gain` |
| C10 | Window, then gamma, then inversion, then colour, for each channel | **decided** | `gamma_comes_before_inversion`, `tone_has_an_order` |
| C11 | Brightness becomes 8 bits by rounding halves up | **decided** | `quantising_rounds_halves_up`, `halves_are_rounded_up` |
| C12 | Neighbouring codes stay apart on the GPU | **decided.** Integers are stored as integers and floats as 32-bit floats. Half floats lost up to 32 codes | `every_case_matches_the_reference`, `random_scenes_match_the_reference_1` |
| C13 | Default density, floor and lighting | **decided.** See `VolumeStyle` in `lens-core` | `a_view_reads_from_the_json_the_host_writes` |
| C14 | When a file is a CT | **elsewhere.** The interface decides which window comes first, from the smallest and the largest sample that the reader has found | |

## Contrast

| | Rule | The engine | Tests |
|---|---|---|---|
| C31 | A channel has one window for all its slices, tiles, zooms and time points | **kept.** Until a full look at the samples is over, it may be one from a glance. The interface lets the window of a channel in which the look found nothing grow with what is seen. The wells of a plate have one window in common there. Somebody can ask for a window for what is in sight, which is then the one window | `the_first_the_middle_and_the_last_time_point_stand_for_all`, `what_is_bright_for_a_moment_does_not_burn_out`, `a_glance_is_soon_over`, `a_glance_at_little_is_final`, `a_window_for_what_is_in_sight_leaves_out_the_rest`, `what_is_beside_the_picture_does_not_count`, `a_window_for_all_there_is_is_the_automatic_one`, `a_glance_looks_only_at_what_is_there`, `a_glance_at_a_slice_asks_for_a_few_parts_of_it` |
| C32 | Which window comes first | **decided.** The file's own, or one that shows what is in enough places: the farther something is from what is usual, the more places must have it. So it holds what is small and bright, but not dust, a filled margin, broken pixels or what was too bright to be measured. What more than a twentieth of the samples have always counts, and nothing vanishes in the background of a mask. `docs/picture.md` has the steps | `a_window_shows_what_is_there`, `one_bright_thing_does_not_darken_the_others`, `glass_beside_tissue_does_not_hide_the_cells`, `a_few_bright_things_do_not_darken_all_others`, `dust_that_stays_does_not_become_more`, `what_many_samples_have_does_not_burn_out`, `nothing_vanishes_in_an_empty_background`, `a_margin_does_not_stretch_the_window`, `a_speck_at_one_end_does_not_move_the_other`, `a_saturated_speck_hides_nothing_else`, `a_mask_does_not_decide_what_is_rare`, `without_a_difference_there_is_no_window`, `single_samples_everywhere_do_not_stretch_the_window`, `averages_do_not_hide_that_samples_were_broken`, `bright_spots_everywhere_are_measurements` |
| C33 | The window of the author wins. Looking at the first time point is not enough | **kept**, with two exceptions, which are defaults of programs and not an author's wish: a window of 0 to 255 on data with more than 8 bits, and a window that is at most 1 wide on whole numbers | `an_8_bit_window_on_16_bit_data_is_not_believed`, `a_window_from_0_to_1_is_believed_for_fractions_only`, `channel_settings_are_read_as_far_as_they_make_sense` |
| C34 | A histogram says what it counted. Its bars have the height of their counts | **kept** | `the_largest_value_lands_in_the_last_bin`, `what_lies_outside_the_edges_is_not_counted`, `physical_values_rise_from_left_to_right`, `a_histogram_looks_at_several_places` |
| C66 | What the contrast cuts off can be seen | **decided.** It was never shown. In slices, values below and above the window have colours of their own, for the channels that ask for it. What equals an end is not cut off | `what_the_window_cuts_off_is_marked`, `marks_stand_for_the_value_that_is_shown`, `only_the_channels_that_ask_for_it_are_marked`, `labels_have_no_marks`, `marks_change_slices_and_nothing_else`, `scenes_with_marks_show_both` |

## Labels

| | Rule | The engine | Tests |
|---|---|---|---|
| C18 | Labels are chosen, never averaged | **kept**, on every zoom, in coarser levels and in volumes | `labels_keep_their_colours_at_every_zoom`, `labels_are_chosen_and_never_mixed` |
| C19, C20 | A mask is what lies above a threshold, compared as whole numbers | **kept.** A window without width is that threshold. In slices the samples are compared before they are averaged. The previous viewer reduces the finished mask, which is the same. In a volume the nearest sample is compared, if the view asks for it | `an_empty_window_knows_which_side_is_bright`, `a_pixel_shows_which_part_of_it_lies_above_a_threshold`, `a_slab_combines_what_lies_above_a_threshold_in_each_slice`, `a_threshold_uses_the_finest_level_that_is_affordable`, `samples_are_compared_first_in_slices_and_nowhere_else` |
| C21 | A file of two numbers is shown as a mask | **decided.** It is black and white anyway. "Mask" is a look that somebody chooses, or that is saved with the file | |
| C24 | Otsu's threshold is the first of the best of 256 bins | **kept,** with the same samples, so that both viewers find the same number. Where those are too much to load, the previous viewer has none, and here they are from chunks that are spread evenly | `otsu_finds_the_same_threshold_as_the_previous_viewer`, `a_volume_has_the_same_threshold_as_in_the_previous_viewer`, `a_large_file_is_judged_by_chunks_that_are_spread_evenly` |
| C22 | A label one sample thick is not stepped over | **kept.** Rays walk from box to box | `every_case_matches_the_reference` |
| C23 | A label has the colour the HDF5 views give it, and 0 is black | **decided.** 0 is black. The others have colours of a new table, because the old formula gave neighbours almost the same one and some were hardly to be seen. No two of its 511 look alike. Identity is the number, never the colour | `labels_can_be_seen_and_told_from_each_other`, `wide_labels_stay_apart_and_never_become_nothing` |

## Channels and colour

| | Rule | The engine | Tests |
|---|---|---|---|
| C25 | Channels are counted from 0. At most eight are shown | **kept.** What a file does not have is left out and named | `channels_are_shown_by_number`, `what_a_source_does_not_have_is_left_out_and_named` |
| C26 | How channels are mixed | **decided.** Colours are added as sRGB code values, in slices and volumes alike, as in the server's previews, ImageJ and napari. The largest component is an option. Projection and mixing are two settings | `channels_add_up_or_the_larger_component_wins`, `every_channel_has_its_own_maximum_and_mean` |
| C27 | A grey level is the code the screen gets | **kept** | `grey_maps_change_nothing` |
| C28 | A colour map is the published one | **decided.** Tables of 256 entries. The shader used to have five stops | `tables_start_and_end_where_they_are_published_to` |
| C29 | The colours of the author win. Otherwise one palette | **decided.** There were four. Two kinds of channels need none of its colours, and leave the best ones to the others: a channel that is named after a plain colour has this one, and light that went through the sample is white. Gray counts as light if no more channels are named after it than there are stains; otherwise it tells nothing about several of them. "R", "G" and "B" are colours only if each of them is there once. Colours of the palette that are near to one in use are left out, or two channels would look the same. The name of a dye is no colour. One channel alone is grey | `the_first_view_follows_the_file`, `a_channel_is_shown_in_the_colour_that_it_is_named_after`, `no_channel_gets_a_colour_like_that_of_another`, `colours_that_cannot_be_told_apart_are_near`, `the_name_of_a_plain_colour_gives_it`, `a_name_says_whether_light_went_through_the_sample`, `gray_is_light_if_no_more_channels_are_named_after_it_than_stains` |
| C64 | Three channels of 8 bits may be a colour picture that does not say so | **decided.** They are one only if nothing speaks against it: the file has no other colours for them, nobody has set their contrast in ImageJ, which the server says, and they have no names, one name for all three that is no colour, only numbers, or are named red, green and blue | `three_channels_of_8_bits_without_colours_are_a_colour_picture`, `three_stains_of_8_bits_have_the_contrast_of_the_file`, `a_photograph_is_recognised_by_what_does_not_speak_against_it`, `a_colour_picture_has_no_names_or_numbers_or_those_of_its_colours`, `a_colour_picture_has_no_other_colours_in_the_file` |
| C63 | Grey in a colour picture is grey on the screen | **decided.** Its three colours share one window. For a photograph of 8 bits it is the full range. For a stack, a series and more bits it goes from 0 to the brightest that was seen. They are loaded together, so that it is grey meanwhile, too | `the_colours_of_a_picture_share_one_window`, `only_labels_and_photographs_have_no_window_to_choose`, `the_window_of_a_colour_begins_at_black`, `stacks_and_series_in_colour_have_a_window_with_8_bits_too`, `the_channels_of_a_colour_picture_appear_together`, `a_stack_in_colour_is_seen_when_the_window_of_its_colours_is_known` |
| C30 | Which channels are shown first | **decided.** Those the file marks, otherwise the first three. Light that went through the sample is not one of these if there is anything else, because it would hide it. Three pictures of it with one name, in red, green and blue, are those of a colour camera and belong together. If a look then finds nothing in any of them, the interface shows the next one as well | `the_first_view_follows_the_file`, `light_through_the_sample_does_not_cover_the_other_channels_at_first`, `a_name_says_whether_light_went_through_the_sample`, `gray_is_light_if_no_more_channels_are_named_after_it_than_stains`, `light_through_the_sample_is_known_by_the_names_that_microscopes_give_it`, `lasers_dyes_and_proteins_are_not_taken_for_light_through_the_sample` |

## Levels

| | Rule | The engine | Tests |
|---|---|---|---|
| C35 | A sample covers half a sample to each side of its centre | **decided.** One rule for drawing, pointing and measuring | `a_position_on_an_edge_belongs_to_the_upper_sample`, `projecting_undoes_the_frame` |
| C36 | An index is the centre of a sample | **kept.** The server's description says so | `levels_round_trip` |
| C37 | A reduced sample is the average of what it covers | **kept** for levels we write | `even_samples_are_halved_on_every_axis`, `whole_numbers_are_rounded_once_halves_up` |
| C38, C39 | Which source sample a reduced one came from | **decided.** Never guessed from sizes. Every level states its scale and offset | `strided_levels_keep_their_first_sample`, `translations_decide_between_averages_and_copies` |
| C40 | The transform of the level acts first, then that of the picture | **kept** | `transforms_of_the_picture_act_after_those_of_the_level` |
| C41 | A level lies where the file says, not stretched over the finest one | **decided** | `levels_lie_where_the_file_says`, `averaged_levels_sit_between_the_samples_they_average` |
| C42 | A slice is a slice of the finest level. A coarser level shows the plane that covers it, or nothing | **decided** | `decimated_levels_name_the_plane_they_show`, `cropped_levels_have_no_coverage_outside`, `a_level_without_the_slice_is_not_used` |
| C43 | Which level is loaded | **decided.** The coarsest that loses nothing on this screen. Level 0 instead, if the server would have to compute that one from a stack, and level 0 is less to load, unless that one is there already or somebody goes on before level 0 could be. If memory is short, the finest that fits, or a finer one if so many of its bricks have a single value that the others fit. On a phone, slices beside other pictures may be coarser to load less, unless the file has chunks for them. The report says so (C60), and the view can ask for all of them | `a_slice_uses_the_coarsest_level_that_is_not_blurred`, `slices_are_kept_while_that_is_affordable`, `a_slice_of_level_0_is_shown_if_it_is_less_to_load`, `a_slice_that_is_dragged_keeps_its_level`, `a_slice_comes_from_the_level_that_is_here_in_time`, `a_mostly_empty_volume_is_shown_one_level_finer`, `small_things_that_no_average_shows_keep_the_level`, `while_time_plays_a_volume_is_no_finer_than_its_size_allows`, `slices_across_a_large_stack_are_shown_coarser`, `slices_with_chunks_of_their_own_stay_exact`, `a_view_that_asks_for_all_gets_all_and_the_report_says_that_there_is_something_to_save` |
| C44 | Less quality only while something moves | **kept.** The report says which one is on the screen | `a_slow_gpu_keeps_up_while_moving_and_finishes_at_rest`, `less_resolution_shows_the_same_place` |

## Space

| | Rule | The engine | Tests |
|---|---|---|---|
| C45 | Which axis runs across and which down in each slice | **decided.** As stored, unless the file knows where the patient's head is. Then patients stand upright (ADR 0010) | `a_layout_can_exchange_rows_and_columns`, `patients_are_upright_however_they_are_stored` |
| C46 | Samples that are not square are not drawn square | **kept** | `anisotropic_slices_keep_their_physical_shape`, `slices_have_the_shape_of_the_specimen` |
| C47 | A small extent is as good as a large one. Metres instead of millimetres change nothing | **decided** | `extents_below_one_unit_keep_their_shape` |
| C48 | A missing unit is not invented | **decided.** If only one axis has none, the others keep theirs, and the interface says that the distance along this one is a guess | `a_missing_unit_is_not_invented`, `long_unit_names_are_understood`, `units_of_different_axes_are_brought_together`, `planes_at_an_unknown_distance_are_as_close_as_pixels_and_it_is_said` |
| C49 | A patient's left is labelled as such, whatever way the picture is turned. Nothing is mirrored | **kept** | `storage_axes_get_patient_directions`, `standard_views_never_mirror`, `conventions_mirror_whole_pixels` |
| C50 | Distances follow the transform that places the picture | **decided** | `spacing_comes_from_the_transform` |
| C51 | A measured distance has a unit only if it is physical | **elsewhere.** The interface measures, in world coordinates that the report gives it | `reports_say_where_a_slice_lies` |
| C52 | A scale bar is as long as it says | **kept.** Its length on the screen follows from what it says. If it would be too long, it says less | `a_bar_is_as_long_as_it_says_and_fits`, `bars_are_round_and_promoted` |
| C53 | A fitted volume stays inside whatever the angle | **kept** | `a_fitted_volume_stays_inside_whatever_the_angle` |

## Volumes

| | Rule | The engine | Tests |
|---|---|---|---|
| C54 | Opacity depends on the way through the specimen, not on the number of steps | **decided** | `uniform_matter_is_as_opaque_as_it_is_thick`, `matter_does_not_change_with_the_level` |
| C55 | A cut shows the data, unlit. A projection is not lit. Interpolation comes before the window | **kept** | `a_cut_shows_the_slice_it_exposes`, `the_maximum_is_the_largest_physical_value`, `the_window_comes_after_interpolation` |
| C65 | A volume in colour has the colours of its samples | **decided.** It is matter in these colours, or their average. The largest red, green and blue of a ray are from different places, and a surface has the colour of one channel, so there is neither. On a bright background only the outside of the matter is seen, and the average shows the rest | `a_volume_in_colour_is_matter_or_an_average`, `matter_in_colour_has_the_colour_of_the_sample`, `colour_volumes_are_averages_unless_they_are_matter` |

## Requests

| | Rule | The engine | Tests |
|---|---|---|---|
| C56, C57 | What happens with a number outside the data | **decided.** The reader refuses it. A view is limited to the data, because a file can change under it | `requests_outside_the_data_are_refused`, `what_a_source_does_not_have_is_left_out_and_named` |
| C58 | Time is chosen, never averaged | **kept** | `each_time_has_its_own_picture` |
| C59 | Data of one file never appears in another | **decided.** The address of a chunk holds the digest of its file (`docs/wire.md`, section 2) | |
| C67 | Going from one picture of a file to the next does not empty the stage | **decided.** An empty stage in between, be it for 70 ms, hides what is different. The picture of a source that was left stays until there is something to see of the next one in every viewport. After a quarter of a second it goes in any case, or it would be taken for the next one. The report says whether it is still there, because a busy engine is late. Between two files the stage is emptied at once | `the_picture_of_a_source_that_was_left_stays_until_the_next_one_is_there`, `the_picture_of_a_source_that_was_left_goes_after_a_quarter_of_a_second`, `a_source_that_is_closed_after_it_was_left_leaves_empty_viewports` |
| C60 | What a picture shows can be told: level, reduction, window, what is missing | **kept.** The report has all of it, and whether it is coarser so that a series keeps its pace | `a_slice_arrives_coarse_first_and_ends_complete`, `peaks_never_hide_what_a_mode_would_show` |
| C61 | A slice in the browser equals the slice from the server | **elsewhere.** There is one renderer, so there is nothing to compare | |
| C62 | Sizes from a file are checked before memory is reserved | **kept** | `hostile_documents_are_refused`, `the_inside_of_a_chain_cannot_grow_without_limit`, `memory_stays_within_its_budget_and_the_texture_limit` |
