/* =============================================================================
 * SpongeNet / BrainChip - NIRS Scanner            FIRMWARE v2.4
 * Strategy A: Sequential TDM with paired dark frames + software averaging
 * -----------------------------------------------------------------------------
 * Target : Arduino Mega 2560
 * Driver : PCA9685 (I2C 0x40) - 16 LEDs, 8x 740nm + 8x 850nm
 * ADC    : AD7606 (SPI, 8ch simultaneous, 16-bit bipolar +/-5V, OS pins = 000)
 * Sensors: 8x VBPW34S + TIA, output rail measured at ~3.276 V
 *
 * All optodes are referred to by their exact PCB silkscreen designator (D1..D32).
 *
 * Serial: 115200 8N1.  Send '?' for the command list.
 * -----------------------------------------------------------------------------
 * CHANGES SINCE v1.1
 *   + ADC handshake fix retained (unconditional conversion wait + direct port
 *     read of BUSY + discard of the first conversions after a reset).
 *   - Chopped acquisition (Strategy B) removed entirely. This is strictly
 *     Strategy A: one dark phase and one lit phase per source.
 *   + Frame-budget guard now applies to BOTH 'a' (samples) and 'w' (settle).
 *     Neither command can push a frame past FRAME_BUDGET_MS.
 *   + Drive ramp now reports ABSOLUTE counts, not lit-minus-dark. The old form
 *     made rail detection impossible on the host: a plateau at signal 9425 with
 *     11987 counts of ambient underneath is sitting exactly on the rail, but
 *     9425 on its own looks perfectly healthy.
 *   + Settling capture retimed so the whole response is visible for a tau of
 *     ~1-2 ms and each slot has room for the new conversion wait.
 *
 * CHANGES SINCE v1.2
 *   The all-zero self-test reads are a WARM-UP problem, not an SPI problem.
 *   They occurred on v1.1 too, before the handshake fix existed, and the dark
 *   test that runs moments later returns perfectly good data. v1.2 allowed the
 *   part only 100 us + 8 x 200 us = 1.7 ms after the RESET pulse.
 *   + adcReset() now waits for the ADC to actually return non-zero data, up to
 *     60 ms, and returns how long it needed. Reported at boot as #ADC_WARMUP.
 *   + selfTest() retries for up to 200 ms and prints the warm-up it measured,
 *     instead of declaring a handshake fault on the first zero.
 *   + sampleBlock() now also computes the WITHIN-block std. Reporting only the
 *     between-block spread cannot separate fast flicker from slow drift.
 *   + New 'n' command: raw dark noise capture, for FFT on the host. Names the
 *     interferer by frequency - ~100 Hz is mains lighting, a few hundred Hz to
 *     a few kHz is a PWM-dimmed lamp, under ~10 Hz is thermal drift.
 *   + Settling and noise captures share one 300-sample buffer (capBuf).
 *
 * CHANGES SINCE v2.3
 *   + 'f<n>' sets the PCA9685 prescale at runtime, and reports the consequences
 *     rather than just the frequency: PWM period, periods per integration
 *     window, and how many periods fit inside the settle time.
 *
 *     READ THIS BEFORE USING IT. Lowering the PWM frequency to lengthen the
 *     on-time is the WRONG direction for this instrument, for two reasons that
 *     both get worse linearly as the frequency falls:
 *
 *       1. The TIA's own time constant is what smooths the PWM into a steady
 *          level. Below roughly tau ~ T_pwm the readings stop being "duty x
 *          amplitude" and become a random sample of on-versus-off states. At
 *          2% duty that is catastrophic: ~2 of 100 samples catch the pulse, so
 *          the relative error goes as 1/sqrt(2), not 1/sqrt(100).
 *       2. The integration window is 100 ms and NO prescale makes that an
 *          integer number of PWM periods - 2500000/(4096*(p+1)) is 5^7/2^k,
 *          never integral. The leftover partial period biases the average by
 *          up to 1/(periods per window). At prescale 3 that is 1/152 = 0.7%.
 *          At prescale 15 it is 1/38 = 2.6%. At prescale 63, 1/9.5 = 10%.
 *
 *     So 'f' exists to MEASURE this trade-off, not to be left at a low value.
 *     It warns whenever a setting makes either number worse than prescale 3.
 *
 *   + 'F<i>' drive-stability sweep. The reason 'f' exists at all was a claim
 *     that low PWM duty makes a source unstable. That claim came from an 8-point
 *     correlation in which drive was perfectly confounded with board position:
 *     the four low-drive sources are exactly the four top/bottom sources, and
 *     their drift was measured on pairs dominated by dark-subtraction residue.
 *     'F' breaks the confound by holding ONE source and ONE geometry fixed and
 *     sweeping only the drive, reporting observed repeatability against the
 *     repeatability predicted from readout noise alone. If low duty really is
 *     unstable, the excess ratio rises as the drive falls. If it does not, the
 *     drift is positional or optical and no PWM change will help.
 * =============================================================================
 */

#include <Wire.h>
#include <SPI.h>

/* ---------------------------------------------------------------------------
 * PIN MAP  (from the system requirements document)
 * ------------------------------------------------------------------------- */
#define PIN_ADC_CONVST   4
#define PIN_ADC_BUSY     5      // Mega 2560: digital 5 = PE3
#define PIN_ADC_RESET    7
#define PIN_ADC_CS      53      // also the Mega hardware SS - must be OUTPUT
// SPI: MISO = 50, SCK = 52  (MOSI 51 unused; the AD7606 is read-only here)
// I2C: SDA = 20, SCL = 21

/* ---------------------------------------------------------------------------
 * TIMING PARAMETERS
 * ------------------------------------------------------------------------- */
// The two settling measurements taken so far (6200 us, then 9700 us) were both
// contaminated by ambient light: every channel returned an identical figure,
// including the unclamped ones, which means the criterion was being tripped by
// room-light excursions rather than by the amplifier. 8000 us is retained as a
// placeholder. RE-MEASURE ONCE THE ENCLOSURE IS SEALED.
#define T_SETTLE_US          8000UL

// Sampling window. To reject mains flicker the window must be an exact integer
// number of mains periods.  50 Hz -> 20.0 ms.  60 Hz -> 16.667 ms.
// 100 samples x 1000 us = 100 ms = 5 mains periods at 50 Hz.
#define SAMPLE_INTERVAL_US   1000UL
#define DEFAULT_N_SAMPLES    100

// Hard requirement: a full 16-source scan in under 5 s.
#define FRAME_BUDGET_MS      5000UL
#define SERIAL_OVERHEAD_MS    250UL   // measured: ~2.7 kB of ASCII at 115200

// ---------------------------------------------------------------------------
// TIA OUTPUT RAIL
// ---------------------------------------------------------------------------
// MEASURED: firing D32 drove six detectors spanning 6.0 to 24.1 mm separation
// to 21462..21475 counts - agreeing to 0.062% across separations where diffuse
// reflectance should differ by ~100x. That is the TIA op-amp clamping against
// its supply rail at 21470 x 152.588 uV = 3.276 V. The ADC's own full scale
// (32767) is never reached, so a saturation test based on ADC full scale is
// blind to it.
#define TIA_RAIL_COUNTS      21400L   // ~60 counts of margin below the clamp
#define TIA_NEAR_RAIL_COUNTS 20000L   // warn here: response is already non-linear

// AD7606 conversion time with OS = 000 is ~4 us. See adcReadAll() for why this
// wait has to be unconditional rather than relying on the BUSY line.
#define ADC_CONV_WAIT_US     10

/* ---------------------------------------------------------------------------
 * SPI CONFIGURATION
 * ------------------------------------------------------------------------- */
#define DEFAULT_SPI_MODE     SPI_MODE2   // confirmed correct on this board
#define SPI_HZ               4000000UL   // Mega maxes out at 8 MHz; 4 is safe

/* ---------------------------------------------------------------------------
 * PCA9685 REGISTERS
 * ------------------------------------------------------------------------- */
#define PCA9685_ADDR         0x40
#define PCA_MODE1            0x00
#define PCA_MODE2            0x01
#define PCA_LED0_ON_L        0x06
#define PCA_PRESCALE         0xFE
#define PCA_PRESCALE_DEFAULT 3      // 1526 Hz - the datasheet MAXIMUM frequency
#define PCA_MODE1_RESTART    0x80
#define PCA_MODE1_AI         0x20
#define PCA_MODE1_SLEEP      0x10
#define PCA_FULL_BIT         0x10   // bit 4 of LEDn_ON_H / LEDn_OFF_H

// ---------------------------------------------------------------------------
// VERIFIED LED MAP  -  established 2026-08-08 by direct camera observation
// ---------------------------------------------------------------------------
// The mapping shipped in optode_map.json was wrong. Driving each PCA9685
// channel in turn and watching the board with an IR-capable camera gave:
//
//     pca ch : 0    2    5    7    8    10   11   12
//     lights : D30  D29  D6   D5   D25  D2   D3   D26     <- all 850 nm
//
//     pca ch : 1, 3, 4, 6, 9, 13, 14, 15                  -> nothing lights
//
// Every 850 nm LED works. Every 740 nm LED (D32, D31, D27, D28, D8, D1, D7,
// D4) is dark. That is not a random driver failure: if 8 of the 16 PCA outputs
// had died at random, the odds of them landing exactly on the 8 channels wired
// to the 740 nm parts are 1 in C(16,8) = 12870. A PCA9685 has no idea what
// wavelength it is driving. The fault is in the 740 nm subcircuit.
//
// Until the 740 nm channels are repaired this is an 8-source, single-wavelength
// system: 8 x 8 = 64 pairs, 56 of them at >= 15 mm separation.
// ---------------------------------------------------------------------------
#define N_LEDS   8
#define N_ADC    8

struct LedInfo {
  const char* name;      // PCB designator
  uint8_t     pcaCh;     // PCA9685 output channel - VERIFIED, not from the JSON
  uint16_t    nm;        // wavelength
};

// Firing order interleaved by region (top / bottom / left column) so that
// consecutive sources are never physically adjacent.
const LedInfo LEDS[N_LEDS] PROGMEM = {
  { "D30",  0, 850 },   // 1  top    x= +8.25 y=+21.5
  { "D26", 12, 850 },   // 2  bottom x= +8.25 y=-21.5
  { "D6",   5, 850 },   // 3  left   x=-23.75 y=+12.5
  { "D2",  10, 850 },   // 4  left   x=-23.75 y= -6.5
  { "D29",  2, 850 },   // 5  top    x= -9.75 y=+21.5
  { "D25",  8, 850 },   // 6  bottom x= -9.75 y=-21.5
  { "D5",   7, 850 },   // 7  left   x=-23.75 y= +2.5
  { "D3",  11, 850 }    // 8  left   x=-23.75 y=-19.5
};

// Channels that drove nothing. Retest with 'p<ch>' after any rework.
const uint8_t DEAD_PCA_CH[8] PROGMEM = { 1, 3, 4, 6, 9, 13, 14, 15 };

// Bit i set = pair (this source, DETS[i]) has separation >= 15 mm.
// autoCalibrate() must target only these. Targeting the brightest of ALL
// eight starves the pairs we actually keep: D30 and D26 each have a 6.9 mm
// neighbour that is discarded from the dataset, and calibrating on it left
// their real pairs at 0.5-41 mV against a 1959 mV target - weak AND jittery.
// Generated from config/optode_map.json; regenerate if the geometry changes.
const uint8_t VALID_MASK[N_LEDS] PROGMEM = {
  0xFE, 0x7F, 0xFD, 0xEF, 0xFF, 0xFF, 0xED, 0xFF
};

const char* const DETS[N_ADC] = { "D15","D10","D14","D12","D20","D22","D24","D19" };

/* ---------------------------------------------------------------------------
 * GLOBAL STATE
 * ------------------------------------------------------------------------- */
uint16_t nSamples      = DEFAULT_N_SAMPLES;
uint32_t settleUs      = T_SETTLE_US;
bool     continuousRun = false;
uint32_t frameId       = 0;
uint8_t  spiMode       = DEFAULT_SPI_MODE;
uint8_t  pcaPrescale   = PCA_PRESCALE_DEFAULT;   // see 'f' - do not change blindly

// Per-LED drive level, indexed by firing order (0..15). 4096 = full-ON bit.
// Anything below 4096 is a PWM duty out of 4096 - see setLedDrive().
uint16_t ledDrive[N_LEDS];

int32_t  sumDark[N_ADC];
int32_t  sumLit [N_ADC];
int16_t  raw    [N_ADC];

// Count of all-zero reads that had to be thrown away and retried. Reported by
// every acquisition command so a creeping hardware fault cannot hide.
uint32_t adcZeroRejects = 0;

bool adcReadOnce(int16_t* out);      // raw read, no zero filtering
bool adcReadAll (int16_t* out);      // zero-filtered read - use this one
void reportRejects(uint32_t before);

// Within-block noise. sampleBlock() fills these alongside the sum, so we can
// tell FAST noise (mains flicker, converter noise - shows up inside a block)
// apart from SLOW drift (shows up only between blocks). Reporting only the
// between-block spread, as v1.2 did, cannot distinguish the two.
int16_t  blkRef [N_ADC];      // first sample of the block, used as an offset
int32_t  blkSum [N_ADC];      // sum of (sample - ref)
int64_t  blkSumSq[N_ADC];     // sum of (sample - ref)^2
uint16_t blkGood  = 0;       // samples actually used in the last block
uint16_t blkZeros = 0;       // all-zero reads discarded from the last block
int16_t  blkMin [N_ADC];
int16_t  blkMax [N_ADC];

// One shared capture buffer, used by both the settling test and the noise
// capture. 300 x 8 x 2 = 4800 bytes of the Mega's 8 kB - do not enlarge without
// re-checking the free-RAM margin.
#define CAP_N 300
static int16_t capBuf[CAP_N][N_ADC];

uint32_t    spiHz = SPI_HZ;      // runtime-adjustable, see 'k'
SPISettings adcSpi(SPI_HZ, MSBFIRST, DEFAULT_SPI_MODE);

/* ---------------------------------------------------------------------------
 * FRAME BUDGET
 * Strategy A: per source, one dark phase and one lit phase, each preceded by a
 * settle. 16 sources. Guarded so that neither 'a' nor 'w' can break the 5 s
 * requirement - v1.1 only guarded 'a', which left 'w' free to blow the budget.
 * ------------------------------------------------------------------------- */
uint32_t frameEstimateMs(uint32_t settle_us, uint16_t n) {
  // round the settle up to whole ms so the estimate is never optimistic
  uint32_t settle_ms = (settle_us + 999UL) / 1000UL;
  return (uint32_t)N_LEDS * (2UL * settle_ms + 2UL * (uint32_t)n)
         + SERIAL_OVERHEAD_MS;
}
uint32_t frameEstimateMs() { return frameEstimateMs(settleUs, nSamples); }

/* =============================================================================
 * PCA9685
 * =========================================================================== */
void pcaWrite(uint8_t reg, uint8_t val) {
  Wire.beginTransmission(PCA9685_ADDR);
  Wire.write(reg);
  Wire.write(val);
  Wire.endTransmission();
}

uint8_t pcaRead(uint8_t reg) {
  Wire.beginTransmission(PCA9685_ADDR);
  Wire.write(reg);
  Wire.endTransmission();
  Wire.requestFrom((uint8_t)PCA9685_ADDR, (uint8_t)1);
  return Wire.available() ? Wire.read() : 0xFF;
}

void pcaInit() {
  pcaWrite(PCA_MODE1, PCA_MODE1_RESTART);
  delay(10);

  // prescale = round(25e6 / (4096 * f)) - 1.  prescale 3 is the datasheet
  // minimum and gives the maximum 1526 Hz. We want the HIGHEST frequency we can
  // get, so that (a) the TIA's own time constant filters the PWM ripple hard
  // and (b) a 100 ms integration window contains ~152 PWM periods, so the
  // leftover partial period contributes a negligible error. That is what makes
  // duty-based drive scaling usable without the ripple corrupting the average.
  pcaWrite(PCA_MODE1, PCA_MODE1_SLEEP);      // prescale is writable only in sleep
  pcaWrite(PCA_PRESCALE, PCA_PRESCALE_DEFAULT);
  pcaWrite(PCA_MODE1, PCA_MODE1_AI);         // wake, auto-increment on
  delayMicroseconds(500);                    // oscillator restart time
  pcaWrite(PCA_MODE1, PCA_MODE1_AI | PCA_MODE1_RESTART);
  pcaWrite(PCA_MODE2, 0x04);                 // OUTDRV = totem pole
  pcaPrescale = PCA_PRESCALE_DEFAULT;
  delay(5);
}

void allLedsOff();      // defined below; pcaSetPrescale needs it to restore a
                        // known output state after the mandatory sleep cycle

/* PWM arithmetic. freq = 25 MHz / (4096 * (prescale+1)). */
uint32_t pcaFreqHz  (uint8_t pre) { return 25000000UL / (4096UL * ((uint32_t)pre + 1UL)); }
uint32_t pcaPeriodUs(uint8_t pre) { return (4096UL * ((uint32_t)pre + 1UL)) / 25UL; }

/* Change the prescale at runtime.
 * The part only accepts PRE_SCALE while asleep, and the outputs are undefined
 * across a sleep cycle, so every LED is explicitly re-driven afterwards. The
 * duty registers are untouched, so brightness in DUTY terms is unchanged - but
 * the MEASURED level can still move, because the TIA smooths a different
 * waveform. Re-calibrate after changing this. */
void pcaSetPrescale(uint8_t pre) {
  if (pre < 3) pre = 3;                       // datasheet minimum, 1526 Hz
  uint8_t old = pcaRead(PCA_MODE1);
  pcaWrite(PCA_MODE1, (uint8_t)((old & ~PCA_MODE1_RESTART) | PCA_MODE1_SLEEP));
  pcaWrite(PCA_PRESCALE, pre);
  pcaWrite(PCA_MODE1, PCA_MODE1_AI);
  delayMicroseconds(500);
  pcaWrite(PCA_MODE1, PCA_MODE1_AI | PCA_MODE1_RESTART);
  pcaPrescale = pre;
  delay(5);
  allLedsOff();                               // known state, not an undefined one
}

/* Report what the current prescale actually costs. The frequency on its own
 * tells you nothing useful; these three derived numbers do. */
void printPwmStatus() {
  uint32_t T   = pcaPeriodUs(pcaPrescale);
  uint32_t win = (uint32_t)nSamples * SAMPLE_INTERVAL_US;
  float periods    = (float)win / (float)T;
  float settlePer  = (float)settleUs / (float)T;

  Serial.print(F("#PWM,prescale,"));           Serial.print(pcaPrescale);
  Serial.print(F(",hz,"));                     Serial.print(pcaFreqHz(pcaPrescale));
  Serial.print(F(",period_us,"));              Serial.print(T);
  Serial.print(F(",periods_per_window,"));     Serial.print(periods, 1);
  Serial.print(F(",settle_periods,"));         Serial.print(settlePer, 1);
  Serial.print(F(",partial_period_bias_pct,"));
  Serial.println(periods > 0.0f ? 100.0f / periods : 999.0f);

  // Smallest on-time currently programmed - the quantity the whole low-duty
  // argument is about.
  uint16_t dmin = 4096;
  for (uint8_t i = 0; i < N_LEDS; i++) if (ledDrive[i] > 0 && ledDrive[i] < dmin) dmin = ledDrive[i];
  if (dmin < 4096) {
    Serial.print(F("#  lowest drive "));       Serial.print(dmin);
    Serial.print(F(" = duty "));               Serial.print(100.0f * dmin / 4096.0f, 2);
    Serial.print(F("% = on-time "));           Serial.print((uint32_t)((uint32_t)dmin * T / 4096UL));
    Serial.println(F(" us"));
  }
  if (periods < 100.0f) {
    Serial.print(F("#  WARN partial-period bias is now "));
    Serial.print(100.0f / periods, 2);
    Serial.println(F("% - at prescale 3 it is 0.66%"));
  }
  if (settlePer < 5.0f) {
    Serial.print(F("#  WARN settle covers only "));
    Serial.print(settlePer, 1);
    Serial.println(F(" PWM periods - raise settle with 'w' or the lit phase is unsettled"));
  }
  if (pcaPrescale > PCA_PRESCALE_DEFAULT) {
    Serial.println(F("#  WARN below 1526 Hz the TIA smooths the PWM less. If duty-scaled"));
    Serial.println(F("#       readings get NOISIER rather than steadier, that is why."));
    Serial.println(F("#       Confirm with 'F<i>' before keeping this setting."));
  }
}

/* Drive one LED at a given level.
 *   drive >= 4096 -> hardware FULL-ON bit, no PWM at all (default, cleanest)
 *   drive == 0    -> hardware FULL-OFF bit
 *   otherwise     -> PWM duty = drive/4096 at 1526 Hz
 * Use duty scaling only with n >= 100. Verify with the 'v' ramp command. */
void setLedDrive(uint8_t ch, uint16_t drive) {
  uint8_t base = PCA_LED0_ON_L + 4 * ch;
  Wire.beginTransmission(PCA9685_ADDR);
  Wire.write(base);
  if (drive >= 4096) {
    Wire.write(0x00);              // ON_L
    Wire.write(PCA_FULL_BIT);      // ON_H  bit4 = FULL ON
    Wire.write(0x00);              // OFF_L
    Wire.write(0x00);              // OFF_H
  } else if (drive == 0) {
    Wire.write(0x00);
    Wire.write(0x00);
    Wire.write(0x00);
    Wire.write(PCA_FULL_BIT);      // OFF_H bit4 = FULL OFF
  } else {
    Wire.write(0x00);              // ON_L   - rising edge at count 0
    Wire.write(0x00);              // ON_H
    Wire.write(drive & 0xFF);      // OFF_L  - falling edge at count `drive`
    Wire.write((drive >> 8) & 0x0F);
  }
  Wire.endTransmission();
}

void ledOn (uint8_t ch) { setLedDrive(ch, 4096); }
void ledOff(uint8_t ch) { setLedDrive(ch, 0);    }

void allLedsOff() {
  for (uint8_t c = 0; c < 16; c++) ledOff(c);
}

/* =============================================================================
 * AD7606
 * =========================================================================== */
// Returns the number of discarded conversions it took before the ADC started
// returning non-zero data, or 255 if it never did.
//
// The all-zero self-test reads seen on both v1.1 (before the handshake fix
// existed) and v1.2 are a WARM-UP problem, not an SPI problem: reads taken
// immediately after the RESET pulse come back as zeros, while reads a few
// hundred ms later - the dark test - are perfectly good. v1.2 waited only
// 100 us + 8 x 200 us = 1.7 ms, which is evidently not enough. We now give the
// part real time and report how much it actually needed.
uint8_t adcReset() {
  digitalWrite(PIN_ADC_RESET, HIGH);
  delayMicroseconds(10);        // datasheet minimum is 50 ns
  digitalWrite(PIN_ADC_RESET, LOW);
  delay(5);                     // let the part come out of reset properly

  // MEASURED: this part needs ~90-130 ms after reset. The v1.3 limit of 60 ms
  // was simply too short, which is why boot reported FAILED while the self-test
  // moments later succeeded at 121 ms. 400 ms gives real margin.
  // Uses the RAW read: zeros are expected here, so they must not be counted as
  // rejects or retried.
  int16_t scratch[N_ADC];
  for (uint16_t i = 0; i < 400; i++) {
    if (adcReadOnce(scratch)) {
      for (uint8_t c = 0; c < N_ADC; c++) {
        if (scratch[c] != 0) {
          // Got live data. Take a few more to be safe, then report.
          for (uint8_t k = 0; k < 4; k++) { adcReadOnce(scratch); delay(1); }
          adcZeroRejects = 0;                // discount the warm-up zeros
          return (uint8_t)(i > 254 ? 254 : i);
        }
      }
    }
    delay(1);
  }
  return 255;                                // never woke up
}

// BUSY is Mega pin 5 = PE3. A digitalRead() takes ~4 us on a 16 MHz AVR and the
// conversion itself is only ~4 us with OS = 000, so a digitalRead poll loop
// CANNOT reliably catch the BUSY pulse - which is why the self-test kept
// reporting "no BUSY pulse seen". That was a measurement artefact, not a wiring
// fault. Correctness must therefore not depend on catching BUSY: we wait out
// the worst-case conversion time unconditionally, and keep BUSY only as a
// backstop for the case where oversampling is ever enabled.
#if defined(__AVR_ATmega2560__)
  #define BUSY_IS_HIGH()  (PINE & _BV(3))          // direct port read, ~0.1 us
#else
  #define BUSY_IS_HIGH()  (digitalRead(PIN_ADC_BUSY) == HIGH)
#endif

// Trigger a simultaneous conversion on all 8 channels and read the results.
// This is the RAW read - callers should normally use adcReadAll() below.
bool adcReadOnce(int16_t* out) {
  digitalWrite(PIN_ADC_CONVST, LOW);
  delayMicroseconds(1);
  digitalWrite(PIN_ADC_CONVST, HIGH);   // rising edge starts the conversion

  delayMicroseconds(ADC_CONV_WAIT_US);  // unconditional - see comment above

  uint32_t t0 = micros();
  while (BUSY_IS_HIGH()) {
    if (micros() - t0 > 1000UL) return false;
  }

  SPI.beginTransaction(adcSpi);
  digitalWrite(PIN_ADC_CS, LOW);
  for (uint8_t i = 0; i < N_ADC; i++) {
    out[i] = (int16_t)SPI.transfer16(0x0000);
  }
  digitalWrite(PIN_ADC_CS, HIGH);
  SPI.endTransaction();
  return true;
}

// An all-zero read across all 8 channels is not a physically possible
// measurement here: the TIA DC offsets sit at ~8900-11500 counts even in a
// sealed box with every LED off, so eight simultaneous exact zeros can only be
// a failed transfer. Observed in the field AFTER warm-up - one good read
// followed 500 us later by an all-zero one - so it is not just a start-up
// artefact and must be caught on every sample, or the zeros get silently
// averaged into every mean and pull the whole frame down.
//
// NOTE: this test assumes a non-zero TIA offset. If a future board revision
// nulls that offset, replace this with a checksum or a BUSY-edge check.
bool adcReadAll(int16_t* out) {
  for (uint8_t attempt = 0; attempt < 4; attempt++) {
    if (!adcReadOnce(out)) return false;
    for (uint8_t c = 0; c < N_ADC; c++) {
      if (out[c] != 0) return true;          // at least one live channel
    }
    adcZeroRejects++;
    delayMicroseconds(50);
  }
  return true;   // give up after 4 tries; the reject counter will show it
}

// counts -> volts, bipolar +/-5 V, 16-bit two's complement
inline float countsToVolts(float counts) { return counts * 5.0f / 32768.0f; }

// delayMicroseconds() is only accurate below ~16383 us, so split long waits.
void settleDelay() {
  uint32_t us = settleUs;
  while (us > 10000UL) { delay(10); us -= 10000UL; }
  if (us) delayMicroseconds((unsigned int)us);
}

/* =============================================================================
 * SAMPLING
 * =========================================================================== */
// Average nSamples ADC frames on a strict SAMPLE_INTERVAL_US grid, so the total
// window is an exact integer number of mains periods.
bool sampleBlock(int32_t* accum) {
  for (uint8_t c = 0; c < N_ADC; c++) {
    accum[c] = 0; blkSum[c] = 0; blkSumSq[c] = 0;
  }
  blkGood = 0; blkZeros = 0;

  uint32_t next = micros();
  for (uint16_t s = 0; s < nSamples; s++) {
    while ((int32_t)(micros() - next) < 0) { /* wait for the slot */ }
    next += SAMPLE_INTERVAL_US;

    if (!adcReadOnce(raw)) return false;

    // An all-zero read is a failed transfer, not a measurement - the TIA sits
    // at ~8700 counts even sealed and dark. EXCLUDE it from the average.
    // Averaging zeros in is what silently scaled a whole ramp dataset by 0.40.
    bool allZero = true;
    for (uint8_t c = 0; c < N_ADC; c++) if (raw[c] != 0) { allZero = false; break; }
    if (allZero) { blkZeros++; adcZeroRejects++; continue; }

    for (uint8_t c = 0; c < N_ADC; c++) {
      accum[c] += raw[c];
      if (blkGood == 0) {
        blkRef[c] = raw[c];  blkMin[c] = raw[c];  blkMax[c] = raw[c];
      } else {
        if (raw[c] < blkMin[c]) blkMin[c] = raw[c];
        if (raw[c] > blkMax[c]) blkMax[c] = raw[c];
      }
      int32_t d = (int32_t)raw[c] - (int32_t)blkRef[c];
      blkSum[c]   += d;
      blkSumSq[c] += (int64_t)d * (int64_t)d;
    }
    blkGood++;
  }
  return blkGood > 0;      // a block with no good samples is a hard failure
}

// Within-block standard deviation, in counts, for one channel.
float blockStd(uint8_t c) {
  if (blkGood < 2) return 0.0f;
  float n    = (float)blkGood;
  float mean = (float)blkSum[c] / n;
  float var  = (float)((double)blkSumSq[c] / n) - mean * mean;
  return var > 0.0f ? sqrt(var) : 0.0f;
}

/* =============================================================================
 * STRATEGY A - one full frame
 *
 * Per source: all LEDs off -> settle -> average nSamples  (dark)
 *             source on    -> settle -> average nSamples  (lit)
 * Nothing else. One dark phase, one lit phase, 16 sources.
 * =========================================================================== */
void runFrame() {
  uint32_t tStart = millis();
  frameId++;

  Serial.print(F("#FRAME,"));          Serial.print(frameId);
  Serial.print(F(","));                Serial.print(tStart);
  Serial.print(F(",mode=A_sequential"));
  Serial.print(F(",nsamp="));          Serial.print(nSamples);
  Serial.print(F(",settle_us="));      Serial.print(settleUs);
  Serial.print(F(",interval_us="));    Serial.println(SAMPLE_INTERVAL_US);
  Serial.print(F("#RAIL,"));           Serial.print(TIA_RAIL_COUNTS);
  Serial.print(F(",near,"));           Serial.println(TIA_NEAR_RAIL_COUNTS);
  Serial.println(F("#COLS,tag,led,pca_ch,nm,n,drive,d0,d1,d2,d3,d4,d5,d6,d7,l0,l1,l2,l3,l4,l5,l6,l7"));

  bool     ok = true;
  uint16_t nRailed = 0, nNearRail = 0, nDarkHigh = 0;
  uint32_t nZeroDrop = 0;

  for (uint8_t i = 0; i < N_LEDS; i++) {
    LedInfo led;
    memcpy_P(&led, &LEDS[i], sizeof(LedInfo));

    // ---- DARK phase: everything off ------------------------------------
    allLedsOff();
    settleDelay();
    if (!sampleBlock(sumDark)) { ok = false; break; }
    uint16_t gDark = blkGood; nZeroDrop += blkZeros;

    // ---- LIT phase ------------------------------------------------------
    setLedDrive(led.pcaCh, ledDrive[i]);
    settleDelay();
    if (!sampleBlock(sumLit)) { ledOff(led.pcaCh); ok = false; break; }
    uint16_t gLit = blkGood; nZeroDrop += blkZeros;
    ledOff(led.pcaCh);

    // ---- rail / ambient check -------------------------------------------
    // The TIA clamps at ~3.276 V, well below the ADC's full scale, so this has
    // to be checked explicitly - the ADC will never report saturation.
    int32_t darkFloor = sumDark[0] / (int32_t)gDark;
    for (uint8_t c = 1; c < N_ADC; c++) {
      int32_t d = sumDark[c] / (int32_t)gDark;
      if (d < darkFloor) darkFloor = d;
    }
    for (uint8_t c = 0; c < N_ADC; c++) {
      int32_t lit  = sumLit [c] / (int32_t)gLit;
      int32_t dark = sumDark[c] / (int32_t)gDark;
      if (lit >= TIA_RAIL_COUNTS) {
        nRailed++;
        Serial.print(F("#CLIP,"));   Serial.print(led.name);
        Serial.print(',');           Serial.print(DETS[c]);
        Serial.print(F(",counts,")); Serial.println(lit);
      } else if (lit >= TIA_NEAR_RAIL_COUNTS) {
        nNearRail++;
      }
      // Ambient has to be judged against the COMMON floor, not against an
      // absolute number: the TIA idles at ~8300 counts with everything off, so
      // a fixed 1000-count threshold fired on all 128 readings every frame and
      // meant nothing. Flag only a channel sitting well above its siblings.
      if (dark > darkFloor + 2000L) nDarkHigh++;
    }

    // ---- emit ------------------------------------------------------------
    // Raw averaged counts for dark and lit. The PC computes signal = lit-dark
    // so that all the science stays on the Python side and stays inspectable.
    Serial.print(F("M,"));
    Serial.print(led.name);   Serial.print(',');
    Serial.print(led.pcaCh);  Serial.print(',');
    Serial.print(led.nm);     Serial.print(',');
    Serial.print(gLit);       Serial.print(',');
    Serial.print(ledDrive[i]);
    for (uint8_t c = 0; c < N_ADC; c++) {
      Serial.print(',');
      Serial.print((float)sumDark[c] / gDark, 2);
    }
    for (uint8_t c = 0; c < N_ADC; c++) {
      Serial.print(',');
      Serial.print((float)sumLit[c] / gLit, 2);
    }
    Serial.println();
  }

  allLedsOff();

  if (!ok) {
    Serial.println(F("#ERR,ADC BUSY timeout - check CONVST/BUSY wiring and RESET"));
  }
  if (nRailed) {
    Serial.print(F("#WARN,")); Serial.print(nRailed);
    Serial.println(F(" reading(s) AT THE TIA RAIL - those pairs carry no information"));
  }
  if (nDarkHigh) {
    Serial.print(F("#WARN,")); Serial.print(nDarkHigh);
    Serial.println(F(" dark reading(s) >2000 counts above the array floor - light leak"));
  }
  Serial.print(F("#END,"));       Serial.print(frameId);
  Serial.print(F(","));           Serial.print(millis() - tStart);
  Serial.print(F(",ms,railed,")); Serial.print(nRailed);
  Serial.print(F(",near_rail,")); Serial.print(nNearRail);
  Serial.print(F(",dark_high,")); Serial.print(nDarkHigh);
  Serial.print(F(",zero_dropped,")); Serial.println(nZeroDrop);
}

/* =============================================================================
 * DIAGNOSTICS
 * =========================================================================== */

// 't' - settling-time capture. Fires one LED and dumps the raw time series so
// you can measure the real TIA settling time instead of trusting the RC calc.
// 200 us x 200 samples = 40 ms, with the switch-on 2 ms in. That resolves a tau
// of ~1-2 ms comfortably and leaves the whole tail visible.
void settlingTest(uint8_t ledIndex) {
  uint32_t rj0 = adcZeroRejects;
  LedInfo led;
  memcpy_P(&led, &LEDS[ledIndex], sizeof(LedInfo));

  // EQUIVALENT-TIME SAMPLING.
  // The old method switched the LED on once and then sampled every 200 us. That
  // fails: sustained fast reads come back all-zero, which is why the capture
  // reported a baseline of exactly 0.00 while the dark test moments earlier
  // read ~8700 counts, and why t_99% came out as exactly one sample interval on
  // all eight channels at once.
  // Instead we repeat the whole off/on cycle once per delay point and take ONE
  // reading at that delay, retrying until it is not all-zero. Every read now
  // happens at a leisurely rate, and the time resolution is set by the delay
  // grid rather than by how fast we can poll the ADC.
  static const uint16_t DELAYS[24] PROGMEM = {
      0,   25,   50,   75,  100,  150,  200,  300,  400,  500,  700, 1000,
   1300, 1600, 2000, 2500, 3000, 4000, 5000, 6000, 8000,10000,12000,15000 };

  Serial.print(F("#SETTLE,")); Serial.print(led.name);
  Serial.print(',');           Serial.print(led.nm);
  Serial.print(F(",drive,"));  Serial.print(ledDrive[ledIndex]);
  Serial.print(F(",rail,"));   Serial.print(TIA_RAIL_COUNTS);
  Serial.println(F(",method,equivalent_time"));
  Serial.println(F("#TCOLS,us,ch0,ch1,ch2,ch3,ch4,ch5,ch6,ch7"));

  // Dark reference, taken the same way, reported at t = -1.
  allLedsOff();
  delay(30);
  int16_t v[N_ADC];
  for (uint8_t k = 0; k < 8; k++) { if (adcReadAll(v)) break; }
  Serial.print(F("T,-1"));
  for (uint8_t c = 0; c < N_ADC; c++) { Serial.print(','); Serial.print(v[c]); }
  Serial.println();

  for (uint8_t i = 0; i < 24; i++) {
    uint16_t d = pgm_read_word(&DELAYS[i]);

    allLedsOff();
    delay(30);                                  // fully back to the dark state
    setLedDrive(led.pcaCh, ledDrive[ledIndex]);
    if (d) delayMicroseconds(d);
    adcReadAll(v);                              // one read, zero-filtered
    ledOff(led.pcaCh);

    Serial.print(F("T,")); Serial.print(d);
    for (uint8_t c = 0; c < N_ADC; c++) { Serial.print(','); Serial.print(v[c]); }
    Serial.println();
  }
  allLedsOff();
  reportRejects(rj0);
  Serial.println(F("#SETTLE_END"));
}

// 'd' - dark/noise characterisation. All LEDs off, repeated blocks, so you can
// read off the offset and the noise floor per channel.
// Print how many all-zero reads had to be discarded during the last command.
// Anything other than 0 here means the ADC link is intermittent - chase it
// before trusting any measurement taken alongside it.
void reportRejects(uint32_t before) {
  uint32_t n = adcZeroRejects - before;
  Serial.print(F("#ZERO_REJECTS,")); Serial.println(n);
  if (n) Serial.println(F("#  *** intermittent ADC reads were caught and retried"));
}

void darkTest() {
  uint32_t rj0 = adcZeroRejects;
  Serial.print(F("#DARK,blocks,20,nsamp,")); Serial.print(nSamples);
  Serial.print(F(",rail,"));                 Serial.println(TIA_RAIL_COUNTS);
  Serial.println(F("#KCOLS,block,ch0..ch7 (mean counts)"));
  Serial.println(F("#WCOLS,block,ch0..ch7 (WITHIN-block std, counts)"));
  allLedsOff();
  delay(100);
  for (uint8_t r = 0; r < 20; r++) {
    if (!sampleBlock(sumDark)) { Serial.println(F("#ERR,ADC timeout")); return; }
    Serial.print(F("K,")); Serial.print(r);
    for (uint8_t c = 0; c < N_ADC; c++) {
      Serial.print(','); Serial.print((float)sumDark[c] / blkGood, 2);
    }
    Serial.print(F(",good,")); Serial.print(blkGood);
    Serial.print(F(",zeros,")); Serial.print(blkZeros);
    Serial.println();
    // Fast noise inside the block. Compare with the between-block spread the
    // host computes: fast >> slow means flicker, slow >> fast means drift.
    Serial.print(F("W,")); Serial.print(r);
    for (uint8_t c = 0; c < N_ADC; c++) {
      Serial.print(','); Serial.print(blockStd(c), 3);
    }
    Serial.println();
  }
  reportRejects(rj0);
  Serial.println(F("#DARK_END"));
}

// 'n' - raw dark noise capture, every LED off. Dumps the un-averaged time
// series so the host can FFT it and name the interferer by its frequency:
// ~100 Hz is mains-driven room lighting, a few hundred Hz to a few kHz is a
// PWM-dimmed LED lamp, under ~10 Hz is thermal drift.
// 250 us x 300 = 75 ms -> 13.3 Hz resolution, valid to 2 kHz.
void noiseCapture() {
  uint32_t rj0 = adcZeroRejects;
  Serial.print(F("#NOISE,dt_us,250,n,")); Serial.print(CAP_N);
  Serial.print(F(",rail,"));              Serial.println(TIA_RAIL_COUNTS);
  Serial.println(F("#NCOLS,us,ch0,ch1,ch2,ch3,ch4,ch5,ch6,ch7"));

  allLedsOff();
  delay(100);

  const uint32_t DT = 250;
  uint32_t next = micros();
  for (uint16_t s = 0; s < CAP_N; s++) {
    while ((int32_t)(micros() - next) < 0) {}
    next += DT;
    adcReadAll(capBuf[s]);
  }

  for (uint16_t s = 0; s < CAP_N; s++) {
    Serial.print(F("Q,")); Serial.print((uint32_t)s * DT);
    for (uint8_t c = 0; c < N_ADC; c++) { Serial.print(','); Serial.print(capBuf[s][c]); }
    Serial.println();
  }
  reportRejects(rj0);
  Serial.println(F("#NOISE_END"));
}

// 'v<n>' - drive ramp. Steps one LED through 16 drive levels and reports every
// detector at each level, in ABSOLUTE counts.
//
// v1.1 reported lit-minus-dark here, which made rail detection impossible on
// the host: a plateau at signal 9425 sitting on 11987 counts of ambient is
// exactly at the 21400 rail, but 9425 on its own looks perfectly healthy. The
// dark reference is emitted once, up front, on its own line.
void driveRamp(uint8_t ledIndex) {
  uint32_t rj0 = adcZeroRejects;
  static const uint16_t DUTIES[16] PROGMEM = {
    16, 32, 64, 96, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048, 3072, 4032, 4096
  };
  LedInfo led;
  memcpy_P(&led, &LEDS[ledIndex], sizeof(LedInfo));

  uint16_t saved = nSamples;
  if (nSamples < 100) nSamples = 100;   // duty scaling needs a long window

  Serial.print(F("#RAMP,"));  Serial.print(led.name);
  Serial.print(',');          Serial.print(led.nm);
  Serial.print(F(",rail,"));  Serial.print(TIA_RAIL_COUNTS);
  Serial.print(F(",nsamp,")); Serial.println(nSamples);
  Serial.println(F("#RCOLS,drive,ch0,ch1,ch2,ch3,ch4,ch5,ch6,ch7 (ABSOLUTE counts)"));

  allLedsOff();
  settleDelay();
  if (!sampleBlock(sumDark)) {
    Serial.println(F("#ERR,ADC timeout")); nSamples = saved; return;
  }
  uint16_t gDark = blkGood;
  Serial.print(F("D,0"));                       // the dark reference row
  for (uint8_t c = 0; c < N_ADC; c++) {
    Serial.print(','); Serial.print((float)sumDark[c] / gDark, 2);
  }
  Serial.println();

  for (uint8_t i = 0; i < 16; i++) {
    uint16_t duty = pgm_read_word(&DUTIES[i]);
    setLedDrive(led.pcaCh, duty);
    settleDelay();
    if (!sampleBlock(sumLit)) { Serial.println(F("#ERR,ADC timeout")); break; }
    uint16_t gLit = blkGood;
    Serial.print(F("R,")); Serial.print(duty);
    for (uint8_t c = 0; c < N_ADC; c++) {
      Serial.print(',');
      Serial.print((float)sumLit[c] / gLit, 2);
    }
    Serial.print(F(",good,")); Serial.print(gLit);
    Serial.print(F(",zeros,")); Serial.print(nSamples - gLit);
    Serial.println();
  }
  allLedsOff();
  nSamples = saved;
  reportRejects(rj0);
  Serial.println(F("#RAMP_END"));
}


// 'S' - SPI stress test. Measures the all-zero dropout rate at four clock
// speeds and two sample rates, so the question "is 4 MHz over jumper wire too
// fast?" gets answered with a number instead of a guess.
//
// Worth knowing before interpreting it: a signal-integrity failure (clock too
// fast, long unshielded wires, no ground return) corrupts BITS - you get wrong,
// random-looking values. An all-zero read on all eight channels at once is a
// different failure: the output register was never loaded. That points at
// conversion timing or device readiness, not at the clock. If the dropout rate
// here is flat across 8/4/2/1 MHz, the clock is not the problem.
void spiStressTest() {
  static const uint32_t CLOCKS[4] PROGMEM = { 8000000UL, 4000000UL, 2000000UL, 1000000UL };
  static const uint16_t RATES[2]  PROGMEM = { 1000, 200 };   // us per sample
  const uint16_t N = 500;

  Serial.println(F("#STRESS,clock_hz,interval_us,reads,zeros,pct"));
  allLedsOff();
  delay(20);

  uint32_t savedHz = spiHz;
  for (uint8_t ci = 0; ci < 4; ci++) {
    uint32_t hz = pgm_read_dword(&CLOCKS[ci]);
    spiHz = hz;
    adcSpi = SPISettings(spiHz, MSBFIRST, spiMode);
    for (uint8_t ri = 0; ri < 2; ri++) {
      uint16_t dt = pgm_read_word(&RATES[ri]);
      uint16_t zeros = 0;
      int16_t  v[N_ADC];
      uint32_t next = micros();
      for (uint16_t k = 0; k < N; k++) {
        while ((int32_t)(micros() - next) < 0) {}
        next += dt;
        adcReadOnce(v);
        bool allZero = true;
        for (uint8_t c = 0; c < N_ADC; c++) if (v[c] != 0) { allZero = false; break; }
        if (allZero) zeros++;
      }
      Serial.print(F("X,"));   Serial.print(hz);
      Serial.print(',');       Serial.print(dt);
      Serial.print(',');       Serial.print(N);
      Serial.print(',');       Serial.print(zeros);
      Serial.print(',');       Serial.println((float)(100.0f * zeros / N), 2);
    }
  }
  spiHz = savedHz;
  adcSpi = SPISettings(spiHz, MSBFIRST, spiMode);
  Serial.println(F("#STRESS_END"));
}


// 'Y' - live dropout monitor. Runs short bursts at the CURRENT clock and prints
// a dropout percentage roughly twice a second, forever, until any character is
// sent. Made for exactly one job: reseat a jumper and watch the number react.
void liveDropoutMonitor() {
  Serial.println(F("#MONITOR,start - reseat wires and watch; send any character to stop"));
  Serial.println(F("#MCOLS,burst,reads,zeros,pct,verdict"));
  allLedsOff();
  int16_t v[N_ADC];
  uint16_t burst = 0;
  while (!Serial.available()) {
    const uint16_t N = 400;
    uint16_t zeros = 0;
    uint32_t next = micros();
    for (uint16_t k = 0; k < N; k++) {
      while ((int32_t)(micros() - next) < 0) {}
      next += 1000;                       // the real acquisition rate
      adcReadOnce(v);
      bool az = true;
      for (uint8_t c = 0; c < N_ADC; c++) if (v[c] != 0) { az = false; break; }
      if (az) zeros++;
    }
    float pct = 100.0f * zeros / N;
    Serial.print(F("Y,")); Serial.print(burst++);
    Serial.print(',');     Serial.print(N);
    Serial.print(',');     Serial.print(zeros);
    Serial.print(',');     Serial.print(pct, 2);
    Serial.print(',');
    if (zeros == 0)      Serial.println(F("CLEAN"));
    else if (pct < 1.0f) Serial.println(F("marginal"));
    else                 Serial.println(F("BAD"));
  }
  while (Serial.available()) Serial.read();
  Serial.println(F("#MONITOR_END"));
}


// 'A' - per-source drive auto-calibration.
//
// Binary-searches each source's drive so its BRIGHTEST detector lands at ~60%
// of the TIA rail. This deliberately sidesteps the PWM linearity question: a
// binary search needs only MONOTONICITY of light versus duty, which is
// guaranteed, not proportionality, which measured 7-18%.
//
// The resulting per-source drive is emitted in every M row, so the host records
// it per measurement. Note for the ML side: because the drive differs per
// source, compare the SHAPE across detectors within a source (e.g. normalise
// each source's 8 readings to their sum) rather than raw amplitudes across
// sources - and mirror that normalisation in the MCX training data.
void autoCalibrate() {
  const int32_t TARGET = (int32_t)((float)TIA_RAIL_COUNTS * 0.60f);
  uint16_t saved = nSamples;
  nSamples = 20;                       // fast blocks; plenty to find a 60% target

  Serial.print(F("#CAL,target_counts,")); Serial.print(TARGET);
  Serial.print(F(",rail,"));             Serial.println(TIA_RAIL_COUNTS);
  Serial.println(F("#CCOLS,led,pca_ch,drive,peak_counts,peak_det,status"));

  for (uint8_t i = 0; i < N_LEDS; i++) {
    LedInfo led; memcpy_P(&led, &LEDS[i], sizeof(LedInfo));

    allLedsOff(); settleDelay();
    if (!sampleBlock(sumDark)) { Serial.println(F("#ERR,ADC")); break; }
    uint16_t gD = blkGood;
    int32_t darkPk = 0;
    for (uint8_t c = 0; c < N_ADC; c++) {
      int32_t d = sumDark[c] / (int32_t)gD;
      if (d > darkPk) darkPk = d;
    }

    uint8_t vmask = pgm_read_byte(&VALID_MASK[i]);
    uint16_t lo = 1, hi = 4096;
    int32_t  peak = 0; uint8_t peakCh = 0;
    for (uint8_t it = 0; it < 12; it++) {
      uint16_t mid = (uint16_t)(((uint32_t)lo + hi) / 2);
      setLedDrive(led.pcaCh, mid); settleDelay();
      if (!sampleBlock(sumLit)) { break; }
      uint16_t gL = blkGood;
      peak = 0;
      for (uint8_t c = 0; c < N_ADC; c++) {
        if (!(vmask & (1 << c))) continue;      // skip pairs we discard anyway
        int32_t v = sumLit[c] / (int32_t)gL;
        if (v > peak) { peak = v; peakCh = c; }
      }
      if (peak > TARGET) hi = mid; else lo = mid;
      if (hi - lo <= 1) break;
    }
    ledDrive[i] = lo;
    setLedDrive(led.pcaCh, lo); settleDelay();
    if (sampleBlock(sumLit)) {
      uint16_t gL = blkGood; peak = 0;
      for (uint8_t c = 0; c < N_ADC; c++) {
        if (!(vmask & (1 << c))) continue;
        int32_t v = sumLit[c] / (int32_t)gL;
        if (v > peak) { peak = v; peakCh = c; }
      }
    }
    ledOff(led.pcaCh);

    Serial.print(F("C,"));  Serial.print(led.name);
    Serial.print(',');      Serial.print(led.pcaCh);
    Serial.print(',');      Serial.print(ledDrive[i]);
    Serial.print(',');      Serial.print(peak);
    Serial.print(',');      Serial.print(DETS[peakCh]);
    Serial.print(',');
    if (ledDrive[i] <= 2)            Serial.println(F("TOO BRIGHT even at minimum drive"));
    else if (ledDrive[i] >= 4095)    Serial.println(F("TOO DIM even at full drive"));
    else if (peak > TIA_RAIL_COUNTS) Serial.println(F("still railed - check by hand"));
    else                             Serial.println(F("ok"));
  }

  allLedsOff();
  nSamples = saved;
  Serial.println(F("#CAL_END"));
}


// 'Z' - link forensics. Classifies 600 consecutive reads and reports the
// PATTERN of failure, which narrows the physical cause before you touch a
// connector:
//
//   all-zero reads      -> the whole 128-bit transfer produced nothing.
//                          MISO open/stuck low, CS never asserted, SCK open,
//                          or VDRIVE unpowered so DOUTA cannot drive.
//   partial-zero reads  -> some channels zero, others not. The transfer partly
//                          worked, so the link is present but marginal - bits
//                          are being lost mid-frame.
//   run lengths         -> long runs of consecutive failures = mechanical
//                          (a contact opening and closing). Alternating
//                          singles = systematic timing, not a loose wire.
void linkForensics() {
  const uint16_t N = 600;
  uint16_t allZero = 0, partZero = 0, good = 0;
  uint16_t transitions = 0, longestRun = 0, run = 0;
  uint16_t zeroPerCh[N_ADC];
  for (uint8_t c = 0; c < N_ADC; c++) zeroPerCh[c] = 0;
  bool prevBad = false;

  Serial.println(F("#LINK,reads,600,interval_us,1000"));
  allLedsOff();
  delay(20);

  int16_t v[N_ADC];
  uint32_t next = micros();
  for (uint16_t k = 0; k < N; k++) {
    while ((int32_t)(micros() - next) < 0) {}
    next += 1000;
    adcReadOnce(v);

    uint8_t nz = 0;
    for (uint8_t c = 0; c < N_ADC; c++) {
      if (v[c] == 0) { nz++; zeroPerCh[c]++; }
    }
    bool bad = (nz > 0);
    if (nz == N_ADC)      allZero++;
    else if (nz > 0)      partZero++;
    else                  good++;

    if (bad) { run++; if (run > longestRun) longestRun = run; }
    else       run = 0;
    if (k && bad != prevBad) transitions++;
    prevBad = bad;
  }

  Serial.print(F("#LINK_CLASS,all_zero,"));  Serial.print(allZero);
  Serial.print(F(",partial_zero,"));         Serial.print(partZero);
  Serial.print(F(",good,"));                 Serial.println(good);
  Serial.print(F("#LINK_PATTERN,transitions,")); Serial.print(transitions);
  Serial.print(F(",longest_bad_run,"));          Serial.println(longestRun);
  Serial.print(F("#LINK_PERCH"));
  for (uint8_t c = 0; c < N_ADC; c++) {
    Serial.print(','); Serial.print(DETS[c]);
    Serial.print('='); Serial.print(zeroPerCh[c]);
  }
  Serial.println();
  Serial.println(F("#LINK_END"));
}

void selfTest() {
  Serial.println(F("#SELFTEST"));

  // --- I2C: is the PCA9685 there? ---
  Wire.beginTransmission(PCA9685_ADDR);
  uint8_t e = Wire.endTransmission();
  Serial.print(F("#  PCA9685 @0x40 ACK: "));
  Serial.println(e == 0 ? F("OK") : F("*** NO RESPONSE - check SDA=20 SCL=21 and power"));
  if (e == 0) {
    Serial.print(F("#  MODE1 = 0x")); Serial.println(pcaRead(PCA_MODE1), HEX);
  }

  // --- AD7606: retry until the part is awake, and report how long it took.
  //     Reads taken too soon after the RESET pulse come back all-zero; reads a
  //     few hundred ms later are fine. Rather than guess the warm-up time, we
  //     measure it and print it.
  // Poll with the RAW read. Using the zero-filtered adcReadAll() here made each
  // polling iteration burn 4 internal retries, so an 8 ms warm-up was reported
  // as 32 "rejects" - an artefact of the instrument, not a hardware fault.
  int16_t a[N_ADC], b[N_ADC];
  bool okA = false, okB = false;
  uint16_t waitedMs = 0;
  uint32_t rjBefore = adcZeroRejects;
  for (uint16_t attempt = 0; attempt < 200; attempt++) {
    okA = adcReadOnce(a);
    bool allZero = true;
    if (okA) for (uint8_t c = 0; c < N_ADC; c++) if (a[c] != 0) { allZero = false; break; }
    if (okA && !allZero) break;
    delay(1);
    waitedMs++;
  }
  adcZeroRejects = rjBefore;        // warm-up zeros are expected, not faults
  delayMicroseconds(500);
  okB = adcReadAll(b);

  Serial.print(F("#  ADC warm-up needed: ")); Serial.print(waitedMs);
  Serial.println(F(" ms"));

  if (okA && okB) {
    Serial.print(F("#  read 1 :"));
    for (uint8_t c = 0; c < N_ADC; c++) { Serial.print(' '); Serial.print(a[c]); }
    Serial.println();
    Serial.print(F("#  read 2 :"));
    for (uint8_t c = 0; c < N_ADC; c++) { Serial.print(' '); Serial.print(b[c]); }
    Serial.println();
    Serial.print(F("#  volts  :"));
    for (uint8_t c = 0; c < N_ADC; c++) { Serial.print(' '); Serial.print(countsToVolts(b[c]), 4); }
    Serial.println();

    bool allZero = true, anyRail = false;
    for (uint8_t c = 0; c < N_ADC; c++) {
      if (b[c] != 0) allZero = false;
      if (b[c] >= TIA_RAIL_COUNTS) anyRail = true;
    }
    if (allZero)
      Serial.println(F("#  *** still all zero after 200 ms - check CS=53, MISO=50, SCK=52, and RESET=7"));
    if (anyRail)
      Serial.println(F("#  *** at least one channel is AT THE TIA RAIL with all LEDs off"));
    Serial.println(F("#  Expect a few hundred counts of offset in a dark enclosure."));
    Serial.println(F("#  Thousands of counts with the LEDs off means ambient light is leaking in."));
  } else {
    Serial.println(F("#  *** ADC read FAILED (BUSY never went low)"));
  }
  Serial.print(F("#  zero-read rejects since boot: "));
  Serial.println(adcZeroRejects);
  Serial.println(F("#SELFTEST_END"));
}

/* =============================================================================
 * 'F' - DRIVE-STABILITY SWEEP
 *
 * The question: does a LOW PWM duty make a source less repeatable?
 *
 * The host-side evidence for that was an 8-point correlation (r = -0.95)
 * between drive and between-run drift. It is worthless on its own, because the
 * four low-drive sources ARE the four top/bottom sources - drive and board
 * position are perfectly confounded, and those sources' weakest pairs were the
 * ones swamped by an unstable light leak.
 *
 * This test removes both confounds. One source, one geometry, one enclosure
 * state, sweeping ONLY the drive. For each drive it reports:
 *
 *   cv_obs   the repeatability actually achieved, across REPS repeats
 *   cv_pred  the repeatability readout noise alone predicts, from the
 *            within-block std of the very same blocks
 *   excess   cv_obs / cv_pred
 *
 * cv_obs rises at low drive no matter what, simply because the signal is
 * smaller - that is why comparing raw CV would prove nothing. EXCESS is the
 * number that matters. If excess climbs as drive falls, low duty really is
 * unstable and a PWM change is worth making. If excess stays flat while cv_obs
 * rises, the source is fine and the drift is somewhere else entirely.
 * =========================================================================== */
void driveStabilitySweep(uint8_t idx) {
  if (idx >= N_LEDS) { Serial.println(F("#ERR,use F<index>, 0..7")); return; }

  LedInfo led; memcpy_P(&led, &LEDS[idx], sizeof(LedInfo));
  const uint16_t DRIVES[] = { 60, 100, 200, 400, 800, 1600 };
  const uint8_t  NDR  = sizeof(DRIVES) / sizeof(DRIVES[0]);
  const uint8_t  REPS = 8;
  const uint8_t  mask = pgm_read_byte(&VALID_MASK[idx]);
  const uint16_t savedDrive = ledDrive[idx];

  Serial.print(F("#DRIVESWEEP,")); Serial.print(led.name);
  Serial.print(F(",pca,"));        Serial.print(led.pcaCh);
  Serial.print(F(",reps,"));       Serial.print(REPS);
  Serial.print(F(",valid_mask,0x")); Serial.println(mask, HEX);
  printPwmStatus();
  Serial.print(F("#  this takes about "));
  Serial.print((uint32_t)NDR * REPS * 2UL * (settleUs / 1000UL + nSamples) / 1000UL);
  Serial.println(F(" s - do not touch the rig"));
  Serial.println(F("#  drive  duty%  on_us   mean_cnt   cv_obs%  cv_pred%  excess  railed"));

  uint32_t before = adcZeroRejects;
  uint32_t T = pcaPeriodUs(pcaPrescale);

  for (uint8_t d = 0; d < NDR; d++) {
    double sum = 0.0, sumSq = 0.0, predVarSum = 0.0;
    uint8_t good = 0, railedAny = 0;

    for (uint8_t r = 0; r < REPS; r++) {
      allLedsOff();
      settleDelay();
      if (!sampleBlock(sumDark)) { Serial.println(F("#ERR,ADC timeout")); goto done; }
      float seDark2 = 0.0f;
      for (uint8_t c = 0; c < N_ADC; c++) {
        if (!(mask & (1 << c))) continue;
        float se = blockStd(c) / sqrt((float)blkGood);
        seDark2 += se * se;
      }
      uint16_t nD = blkGood;
      int32_t darkAcc[N_ADC];
      for (uint8_t c = 0; c < N_ADC; c++) darkAcc[c] = sumDark[c];

      setLedDrive(led.pcaCh, DRIVES[d]);
      settleDelay();
      if (!sampleBlock(sumLit)) { ledOff(led.pcaCh); Serial.println(F("#ERR,ADC timeout")); goto done; }
      float seLit2 = 0.0f;
      double S = 0.0;
      for (uint8_t c = 0; c < N_ADC; c++) {
        if (!(mask & (1 << c))) continue;
        float se = blockStd(c) / sqrt((float)blkGood);
        seLit2 += se * se;
        double lit  = (double)sumLit[c]  / (double)blkGood;
        double dark = (double)darkAcc[c] / (double)nD;
        if (lit >= (double)TIA_NEAR_RAIL_COUNTS) railedAny = 1;
        S += lit - dark;
      }
      ledOff(led.pcaCh);

      sum += S; sumSq += S * S; predVarSum += (double)(seDark2 + seLit2);
      good++;
    }

    if (good < 2) continue;
    double mean = sum / good;
    double var  = sumSq / good - mean * mean;
    if (var < 0.0) var = 0.0;
    double cvObs  = (mean != 0.0) ? 100.0 * sqrt(var) / fabs(mean) : 0.0;
    double cvPred = (mean != 0.0) ? 100.0 * sqrt(predVarSum / good) / fabs(mean) : 0.0;
    double excess = (cvPred > 0.0) ? cvObs / cvPred : 0.0;

    Serial.print(F("#  "));
    Serial.print(DRIVES[d]);                                     Serial.print(F("  "));
    Serial.print(100.0f * DRIVES[d] / 4096.0f, 2);               Serial.print(F("  "));
    Serial.print((uint32_t)((uint32_t)DRIVES[d] * T / 4096UL));  Serial.print(F("  "));
    Serial.print(mean, 1);                                       Serial.print(F("  "));
    Serial.print(cvObs, 3);                                      Serial.print(F("  "));
    Serial.print(cvPred, 3);                                     Serial.print(F("  "));
    Serial.print(excess, 2);                                     Serial.print(F("  "));
    Serial.println(railedAny);
  }

done:
  ledOff(led.pcaCh);
  ledDrive[idx] = savedDrive;
  Serial.println(F("#  EXCESS is the number that matters, not cv_obs."));
  Serial.println(F("#  excess climbing as drive falls -> low duty really is unstable."));
  Serial.println(F("#  excess flat                    -> the source is fine, look elsewhere."));
  reportRejects(before);
  Serial.println(F("#DRIVESWEEP_END"));
}

void printHelp() {
  Serial.println(F("#HELP SpongeNet scanner v2.4 - Strategy A, 850nm only"));
  Serial.println(F("#  s      single frame"));
  Serial.println(F("#  c      toggle continuous frames"));
  Serial.println(F("#  d      dark / noise-floor test (20 blocks, all LEDs off)"));
  Serial.println(F("#  n      raw dark noise capture (75 ms time series, for FFT)"));
  Serial.println(F("#  t<n>   settling-time capture using LED index n (default 0 = D32)"));
  Serial.println(F("#  v<n>   drive ramp on LED index n (absolute counts, finds the rail)"));
  Serial.println(F("#  l<n>   hold LED index n ON (visual / manual check)"));
  Serial.println(F("#  x      all LEDs off"));
  Serial.println(F("#  p<ch>  drive RAW PCA9685 channel 0-15 (bypasses the verified map)"));
  Serial.println(F("#  g<n>   set drive for ALL LEDs (0..4096; 4096 = full-ON, no PWM)"));
  Serial.println(F("#  G      print the per-LED drive table"));
  Serial.println(F("#  a<n>   set samples per phase (budget-checked)"));
  Serial.println(F("#  w<n>   set settle time in us (budget-checked)"));
  Serial.println(F("#  m<0-3> set SPI mode for the AD7606"));
  Serial.println(F("#  S      SPI stress test (dropout rate vs clock and sample rate)"));
  Serial.println(F("#  Y      LIVE dropout monitor - reseat wires and watch the number"));
  Serial.println(F("#  Z      link forensics - classifies HOW the reads fail"));
  Serial.println(F("#  A      auto-calibrate per-source drive (binary search to 60% of rail)"));
  Serial.println(F("#  B<i>,<d> set drive for ONE source, e.g. B3,1024"));
  Serial.println(F("#  k<0-3> SPI clock: 0=8MHz 1=4MHz 2=2MHz 3=1MHz"));
  Serial.println(F("#  f<n>   PCA9685 prescale 3..255 (3 = 1526 Hz = the max, and the"));
  Serial.println(F("#         default). HIGHER n = LOWER frequency = longer on-time but"));
  Serial.println(F("#         WORSE averaging. f with no argument just reports. Re-run"));
  Serial.println(F("#         'A' after changing it."));
  Serial.println(F("#  F<i>   drive-stability sweep on source i - settles whether low PWM"));
  Serial.println(F("#         duty is actually what makes a source drift (~10 s)"));
  Serial.println(F("#  r      reset the AD7606"));
  Serial.println(F("#  i      self test"));
  Serial.println(F("#  ?      this help"));
  Serial.print  (F("#  LED index order: "));
  for (uint8_t i = 0; i < N_LEDS; i++) {
    LedInfo l; memcpy_P(&l, &LEDS[i], sizeof(LedInfo));
    Serial.print(i); Serial.print('='); Serial.print(l.name); Serial.print(' ');
  }
  Serial.println();
}

void printTiming() {
  Serial.print(F("#TIMING,settle_us,"));  Serial.print(settleUs);
  Serial.print(F(",nsamp,"));             Serial.print(nSamples);
  Serial.print(F(",frame_est_ms,"));      Serial.print(frameEstimateMs());
  Serial.print(F(",budget_ms,"));         Serial.println(FRAME_BUDGET_MS);
}

/* =============================================================================
 * SETUP / LOOP
 * =========================================================================== */
void setup() {
  Serial.begin(115200);
  while (!Serial) { ; }
  Serial.setTimeout(50);      // keep parseInt() from stalling on the command parser
  delay(200);

  pinMode(PIN_ADC_CONVST, OUTPUT);  digitalWrite(PIN_ADC_CONVST, HIGH);
  pinMode(PIN_ADC_RESET,  OUTPUT);  digitalWrite(PIN_ADC_RESET,  LOW);
  pinMode(PIN_ADC_CS,     OUTPUT);  digitalWrite(PIN_ADC_CS,     HIGH);
  pinMode(PIN_ADC_BUSY,   INPUT);

  SPI.begin();

  Wire.begin();
  Wire.setClock(400000);            // 400 kHz - a slow bus costs ~600 us per LED switch

  for (uint8_t i = 0; i < N_LEDS; i++) ledDrive[i] = 4096;   // full-ON by default

  uint8_t warm = adcReset();
  pcaInit();
  allLedsOff();

  Serial.println(F("#BOOT,SpongeNet NIRS scanner,StrategyA,v2.4"));
  Serial.print(F("#ADC_WARMUP,"));
  if (warm == 255) Serial.println(F("FAILED - ADC never returned non-zero data"));
  else { Serial.print(warm); Serial.println(F(",ms after reset")); }
  Serial.println(F("#ADC,AD7606,16bit,bipolar,+/-5V,LSB=152.588uV,OS=000"));
  Serial.print(F("#TIA_RAIL,")); Serial.print(TIA_RAIL_COUNTS);
  Serial.println(F(",counts (~3.276 V) - measured, NOT the ADC full scale"));
  Serial.print(F("#LEDMAP,verified,")); Serial.print(N_LEDS);
  Serial.println(F(",sources,850nm only"));
  Serial.print(F("#DEAD_PCA_CH"));
  for (uint8_t i = 0; i < 8; i++) { Serial.print(','); Serial.print(pgm_read_byte(&DEAD_PCA_CH[i])); }
  Serial.println(F(" - all 740nm LEDs are dark, see the LED map comment"));
  printTiming();
  printPwmStatus();      // the host records this per run - a changed prescale
                         // silently invalidates a calibration otherwise
  selfTest();
  printHelp();
  Serial.println(F("#READY"));
}

/* ---------------------------------------------------------------------------
 * COMMAND PARSER
 *
 * v1.6 and earlier read one character, then IMMEDIATELY peeked for a digit:
 *
 *     char cmd = Serial.read();
 *     if (Serial.peek() >= '0' && Serial.peek() <= '9') arg = Serial.parseInt();
 *
 * At 115200 baud a byte arrives every 86.8 us, but a loop() iteration takes a
 * few microseconds. So 'l' was read and peek() ran long before '2' landed:
 * peek() returned -1, arg stayed -1, and 'case l' fell through in silence. The
 * orphaned '2' was then read as its own command and discarded by default:.
 * Commands without arguments ('?', 's', 'd') were unaffected, which is exactly
 * the reported symptom. The Python --drive path sent 'g<n>' the same way and
 * raced identically.
 *
 * Fixed by buffering a whole line before parsing anything. Dispatch happens on
 * newline OR after 60 ms of silence, so it works with every Serial Monitor
 * line-ending setting including "No line ending".
 * ------------------------------------------------------------------------- */
#define CMD_BUF_LEN 16
char     cmdBuf[CMD_BUF_LEN];
uint8_t  cmdLen  = 0;
uint32_t lastRxMs = 0;

void handleCommand(const char* line) {
  char cmd = line[0];
  bool hasArg = (line[1] >= '0' && line[1] <= '9');
  long arg = hasArg ? atol(line + 1) : -1;

  // optional second argument after a ',' or ':' -> "B3,1024"
  long arg2 = -1;
  for (const char* q = line + 1; *q; q++) {
    if (*q == ',' || *q == ':') { arg2 = atol(q + 1); break; }
  }

  // Always acknowledge, so a command can never fail silently again.
  Serial.print(F("#CMD,")); Serial.print(line);
  Serial.print(F(",arg,"));
  if (hasArg) Serial.println(arg); else Serial.println(F("none"));

  switch (cmd) {
      case 's': runFrame(); break;
      case 'c':
        continuousRun = !continuousRun;
        Serial.print(F("#CONTINUOUS,")); Serial.println(continuousRun ? F("on") : F("off"));
        break;
      case 'd': darkTest(); break;
      case 'n': noiseCapture(); break;
      case 't': settlingTest((arg >= 0 && arg < N_LEDS) ? arg : 0); break;
      case 'v': driveRamp((arg >= 0 && arg < N_LEDS) ? arg : 0); break;

      case 'g':
        if (arg >= 0 && arg <= 4096) {
          for (uint8_t i = 0; i < N_LEDS; i++) ledDrive[i] = (uint16_t)arg;
          Serial.print(F("#DRIVE_ALL,")); Serial.println(arg);
        } else {
          Serial.println(F("#ERR,drive must be 0..4096"));
        }
        break;
      case 'G':
        Serial.print(F("#DRIVE"));
        for (uint8_t i = 0; i < N_LEDS; i++) {
          LedInfo l; memcpy_P(&l, &LEDS[i], sizeof(LedInfo));
          Serial.print(','); Serial.print(l.name);
          Serial.print('='); Serial.print(ledDrive[i]);
        }
        Serial.println();
        break;

      case 'l':
        if (arg >= 0 && arg < N_LEDS) {
          LedInfo l; memcpy_P(&l, &LEDS[arg], sizeof(LedInfo));
          allLedsOff(); setLedDrive(l.pcaCh, ledDrive[arg]);
          Serial.print(F("#LED_ON,"));    Serial.print(l.name);
          Serial.print(F(",pca_ch="));    Serial.print(l.pcaCh);
          Serial.print(F(",nm="));        Serial.print(l.nm);
          Serial.print(F(",drive="));     Serial.println(ledDrive[arg]);
        }
        break;
      case 'x': allLedsOff(); Serial.println(F("#ALL_OFF")); break;
      case 'p':
        // Drive a RAW PCA9685 channel, bypassing the verified table. This is
        // how the dead 740 nm lines get retested after any rework.
        if (arg >= 0 && arg <= 15) {
          allLedsOff(); setLedDrive((uint8_t)arg, 4096);
          Serial.print(F("#RAW_CH_ON,")); Serial.print(arg);
          Serial.println(F(" (full-ON) - look with an IR camera, then send x"));
        } else {
          Serial.println(F("#ERR,raw channel must be 0..15"));
        }
        break;

      // ---- budget-guarded timing controls --------------------------------
      // v1.1 guarded 'a' but not 'w', so a large settle time could silently
      // blow the 5 s requirement. Both now go through the same check.
      case 'a':
        if (arg > 0 && arg <= 1000) {
          uint32_t est = frameEstimateMs(settleUs, (uint16_t)arg);
          if (est <= FRAME_BUDGET_MS) {
            nSamples = (uint16_t)arg;
            printTiming();
          } else {
            Serial.print(F("#ERR,rejected: frame would be "));
            Serial.print(est); Serial.print(F(" ms, budget is "));
            Serial.print(FRAME_BUDGET_MS); Serial.println(F(" ms"));
            // largest n that still fits, given the current settle time
            long maxN = ((long)FRAME_BUDGET_MS - (long)SERIAL_OVERHEAD_MS
                         - (long)N_LEDS * 2L * (long)(settleUs / 1000UL))
                        / (2L * N_LEDS);
            Serial.print(F("#  max n at settle_us="));
            Serial.print(settleUs); Serial.print(F(" is "));
            Serial.println(maxN > 0 ? maxN : 0);
          }
        } else {
          Serial.println(F("#ERR,samples must be 1..1000"));
        }
        break;
      case 'w':
        if (arg >= 0 && arg <= 200000L) {
          uint32_t est = frameEstimateMs((uint32_t)arg, nSamples);
          if (est <= FRAME_BUDGET_MS) {
            settleUs = (uint32_t)arg;
            printTiming();
          } else {
            Serial.print(F("#ERR,rejected: frame would be "));
            Serial.print(est); Serial.print(F(" ms, budget is "));
            Serial.print(FRAME_BUDGET_MS); Serial.println(F(" ms"));
            long maxS = ((long)FRAME_BUDGET_MS - (long)SERIAL_OVERHEAD_MS
                         - 2L * (long)N_LEDS * (long)nSamples)
                        / (2L * N_LEDS);
            Serial.print(F("#  max settle at n="));
            Serial.print(nSamples); Serial.print(F(" is "));
            Serial.print(maxS > 0 ? maxS * 1000L : 0L);   // report in us, as 'w' expects
            Serial.println(F(" us"));
          }
        } else {
          Serial.println(F("#ERR,settle must be 0..200000 us"));
        }
        break;

      case 'm':
        if (arg >= 0 && arg <= 3) {
          const uint8_t modes[4] = { SPI_MODE0, SPI_MODE1, SPI_MODE2, SPI_MODE3 };
          spiMode = modes[arg];
          adcSpi = SPISettings(spiHz, MSBFIRST, spiMode);
          Serial.print(F("#SPI_MODE,")); Serial.println(arg);
          adcReadAll(raw);
          Serial.print(F("#  raw:"));
          for (uint8_t c = 0; c < N_ADC; c++) { Serial.print(' '); Serial.print(raw[c]); }
          Serial.println();
        }
        break;
      case 'r': adcReset(); Serial.println(F("#ADC_RESET")); break;
      case 'S': spiStressTest(); break;
      case 'Y': liveDropoutMonitor(); break;
      case 'Z': linkForensics(); break;
      case 'A': autoCalibrate(); break;
      case 'B':
        if (arg >= 0 && arg < N_LEDS && arg2 >= 0 && arg2 <= 4096) {
          ledDrive[arg] = (uint16_t)arg2;
          LedInfo l; memcpy_P(&l, &LEDS[arg], sizeof(LedInfo));
          Serial.print(F("#DRIVE_ONE,")); Serial.print(l.name);
          Serial.print(','); Serial.println(ledDrive[arg]);
        } else {
          Serial.println(F("#ERR,use B<index>,<drive>  e.g. B3,1024"));
        }
        break;
      case 'k':
        // 0 = 8 MHz, 1 = 4 MHz, 2 = 2 MHz, 3 = 1 MHz
        if (arg >= 0 && arg <= 3) {
          const uint32_t hz[4] = { 8000000UL, 4000000UL, 2000000UL, 1000000UL };
          spiHz = hz[arg];
          adcSpi = SPISettings(spiHz, MSBFIRST, spiMode);
          Serial.print(F("#SPI_HZ,")); Serial.println(spiHz);
        }
        break;
      case 'f':
        // No argument (or 'f' alone) = report only. This is deliberately not a
        // silent setter: every change prints what it costs.
        if (!hasArg) {
          printPwmStatus();
        } else if (arg >= 3 && arg <= 255) {
          pcaSetPrescale((uint8_t)arg);
          printPwmStatus();
          Serial.println(F("#  drives are unchanged in DUTY, but the measured level may"));
          Serial.println(F("#  move because the TIA now smooths a different waveform."));
          Serial.println(F("#  Re-run 'A' before trusting any frame."));
        } else {
          Serial.println(F("#ERR,prescale must be 3..255 (3 = 1526 Hz = fastest = default)"));
        }
        break;
      case 'F': driveStabilitySweep(hasArg ? (uint8_t)arg : (uint8_t)N_LEDS); break;
      case 'i': selfTest(); break;
      case '?': printHelp(); printTiming(); printPwmStatus(); break;
      default:
        Serial.print(F("#ERR,unknown command '"));
        Serial.print(cmd); Serial.println(F("' - send ? for the list"));
        break;
    }
}

void loop() {
  while (Serial.available()) {
    char c = Serial.read();
    lastRxMs = millis();
    if (c == '\n' || c == '\r') {
      if (cmdLen) { cmdBuf[cmdLen] = 0; cmdLen = 0; handleCommand(cmdBuf); }
    } else if (cmdLen < CMD_BUF_LEN - 1) {
      cmdBuf[cmdLen++] = c;
    }
  }

  // No line ending configured? Dispatch once the sender goes quiet.
  if (cmdLen && (millis() - lastRxMs) > 60UL) {
    cmdBuf[cmdLen] = 0; cmdLen = 0; handleCommand(cmdBuf);
  }

  if (continuousRun) runFrame();
}
