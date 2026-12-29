package filters

// unshuffle puts numbers together, of which all the first bytes come first, then all the second ones, and
// so on. Like that they are packed better. What is left at the end stays where it is.
func unshuffle(data []byte, _ int64, settings settings) ([]byte, error) {
	element := int(settings.at(0)) // how many bytes a number has
	if element < 2 || len(data) < 2*element {
		return data, nil
	}
	joined := make([]byte, len(data))
	joinBytes(joined, data, element)
	return joined, nil
}

func joinBytes(joined, data []byte, element int) {
	count := len(data) / element
	copy(joined[count*element:], data[count*element:])
	switch element {
	case 2:
		a, b := data[:count], data[count:2*count]
		for i := range a {
			joined[2*i], joined[2*i+1] = a[i], b[i]
		}
	case 4:
		a, b, c, d := data[:count], data[count:2*count], data[2*count:3*count], data[3*count:4*count]
		for i := range a {
			number := uint32(a[i]) | uint32(b[i])<<8 | uint32(c[i])<<16 | uint32(d[i])<<24
			little.PutUint32(joined[4*i:], number)
		}
	default:
		for part := range element {
			for i, value := range data[part*count:][:count] {
				joined[i*element+part] = value
			}
		}
	}
}

// joinBits does the same with bits: all the lowest bits of the numbers come first, then the next ones, and
// so on. There are 8 numbers, or a multiple of that. room has as many bytes as the data.
func joinBits(joined, data, room []byte, element int) {
	count := len(data) / element
	eighth := count / 8
	for part := range element {
		bits, bytes := data[part*count:][:count], room[part*count:][:count]
		for i := range eighth {
			// Each byte has one bit of 8 numbers. The square is turned, so that each has 8 bits of one.
			square := uint64(bits[i]) | uint64(bits[i+eighth])<<8 | uint64(bits[i+2*eighth])<<16 |
				uint64(bits[i+3*eighth])<<24 | uint64(bits[i+4*eighth])<<32 | uint64(bits[i+5*eighth])<<40 |
				uint64(bits[i+6*eighth])<<48 | uint64(bits[i+7*eighth])<<56
			turned := (square ^ square>>7) & 0x00aa00aa00aa00aa
			square ^= turned ^ turned<<7
			turned = (square ^ square>>14) & 0x0000cccc0000cccc
			square ^= turned ^ turned<<14
			turned = (square ^ square>>28) & 0x00000000f0f0f0f0
			square ^= turned ^ turned<<28
			little.PutUint64(bytes[8*i:], square)
		}
	}
	if element == 1 {
		copy(joined, room)
		return
	}
	joinBytes(joined, room, element)
}
