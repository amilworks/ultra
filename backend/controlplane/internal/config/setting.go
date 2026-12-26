package config

import (
	"errors"
	"fmt"
	"os"
	"strconv"
	"strings"
	"time"
)

// settings has a check for every variable that is declared with Setting.
var settings []func() error

// Setting declares a variable that is read where it is used, and returns the function that
// reads it. Make it a package variable: Load checks all of them before the server starts.
func Setting[T any](name string, fallback T, parse func(string) (T, error)) func() T {
	settings = append(settings, func() error {
		_, err := read(name, fallback, parse)
		return err
	})
	return func() T {
		value, _ := read(name, fallback, parse)
		return value
	}
}

// read returns the fallback for a variable that is not set or empty. Its error has the name
// of the variable but not the value, which could be a secret in the wrong place.
func read[T any](name string, fallback T, parse func(string) (T, error)) (T, error) {
	raw := strings.TrimSpace(os.Getenv(name))
	if raw == "" {
		return fallback, nil
	}
	value, err := parse(raw)
	if err != nil {
		return fallback, fmt.Errorf("%s %w", name, err)
	}
	return value, nil
}

// Switch reads on or off, in the words people use for it.
func Switch(raw string) (bool, error) {
	switch strings.ToLower(raw) {
	case "true", "t", "1", "on", "yes", "enabled":
		return true, nil
	case "false", "f", "0", "off", "no", "disabled":
		return false, nil
	}
	return false, errors.New("must be true or false")
}

// AtLeast reads a whole number that is not below least.
func AtLeast[N int | int64](least N) func(string) (N, error) {
	return func(raw string) (N, error) {
		value, err := strconv.ParseInt(raw, 10, 64)
		if err != nil || value < int64(least) {
			return 0, fmt.Errorf("must be a whole number, %d or more", least)
		}
		return N(value), nil
	}
}

// Seconds reads a whole number of seconds that is not below least.
func Seconds(least int) func(string) (time.Duration, error) {
	return func(raw string) (time.Duration, error) {
		value, err := AtLeast(least)(raw)
		return time.Duration(value) * time.Second, err
	}
}
