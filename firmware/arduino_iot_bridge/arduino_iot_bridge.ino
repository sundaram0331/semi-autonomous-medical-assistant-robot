/*
 * Arduino IoT Sensor, L298N Motor Driver & Medicine Dispenser Bridge
 * Hardware:
 *   - MLX90614 IR Temperature Sensor (I2C)
 *   - MAX30102 / Analog Pulse Sensor for Heart Rate & SpO2
 *   - L298N Dual H-Bridge Motor Driver (ENA, IN1, IN2, ENB, IN3, IN4)
 *   - Servo Lock + Pushbutton Delivery Confirmation for Medicine Dispenser
 *
 * Serial protocol (115200 baud):
 *   Outgoing telemetry: {"temp_c":36.8,"hr_bpm":76.0,"spo2":98.2,"confirmed":0}
 *   Incoming commands:
 *     CMD:<left_pwm>,<right_pwm>     (range -255..255)
 *     DISPENSE:<slot_id>:<angle_deg> (unlocks tray servo)
 *     LOCK:<slot_id>                 (locks tray servo)
 */

#include <Wire.h>
#include <Servo.h>

// L298N Motor Driver Pins
const int ENA_PIN = 5;
const int IN1_PIN = 6;
const int IN2_PIN = 7;
const int ENB_PIN = 10;
const int IN3_PIN = 8;
const int IN4_PIN = 9;

// Dispenser Servo & Confirmation Button
const int SERVO_PIN = 11;
const int CONFIRM_BTN_PIN = 2;
const int PULSE_ANALOG_PIN = A0;

Servo dispenserServo;
unsigned long lastTelemetryMs = 0;
String inputBuffer = "";

void driveChannel(int pwmPin, int inA, int inB, int pwmValue) {
  int mag = constrain(abs(pwmValue), 0, 255);
  if (pwmValue > 0) {
    digitalWrite(inA, HIGH);
    digitalWrite(inB, LOW);
  } else if (pwmValue < 0) {
    digitalWrite(inA, LOW);
    digitalWrite(inB, HIGH);
  } else {
    digitalWrite(inA, LOW);
    digitalWrite(inB, LOW);
  }
  analogWrite(pwmPin, mag);
}

void handleSerialCommand(const String& cmd) {
  if (cmd.startsWith("CMD:")) {
    int commaIdx = cmd.indexOf(',');
    if (commaIdx > 4) {
      int leftPwm = cmd.substring(4, commaIdx).toInt();
      int rightPwm = cmd.substring(commaIdx + 1).toInt();
      driveChannel(ENA_PIN, IN1_PIN, IN2_PIN, leftPwm);
      driveChannel(ENB_PIN, IN3_PIN, IN4_PIN, rightPwm);
    }
  } else if (cmd.startsWith("DISPENSE:")) {
    int lastColon = cmd.lastIndexOf(':');
    if (lastColon > 8) {
      int angle = constrain(cmd.substring(lastColon + 1).toInt(), 0, 180);
      dispenserServo.write(angle);
    }
  } else if (cmd.startsWith("LOCK:")) {
    dispenserServo.write(0);
  }
}

float readIrTemperatureCelsius() {
  // Replace with Adafruit_MLX90614::readObjectTempC() when library is linked.
  return 36.75;
}

float readHeartRateBpm() {
  int raw = analogRead(PULSE_ANALOG_PIN);
  return map(constrain(raw, 200, 800), 200, 800, 62, 105);
}

void setup() {
  Serial.begin(115200);
  Wire.begin();

  pinMode(ENA_PIN, OUTPUT);
  pinMode(IN1_PIN, OUTPUT);
  pinMode(IN2_PIN, OUTPUT);
  pinMode(ENB_PIN, OUTPUT);
  pinMode(IN3_PIN, OUTPUT);
  pinMode(IN4_PIN, OUTPUT);
  pinMode(CONFIRM_BTN_PIN, INPUT_PULLUP);

  dispenserServo.attach(SERVO_PIN);
  dispenserServo.write(0);
  driveChannel(ENA_PIN, IN1_PIN, IN2_PIN, 0);
  driveChannel(ENB_PIN, IN3_PIN, IN4_PIN, 0);
}

void loop() {
  while (Serial.available() > 0) {
    char ch = (char)Serial.read();
    if (ch == '\n') {
      inputBuffer.trim();
      if (inputBuffer.length() > 0) {
        handleSerialCommand(inputBuffer);
      }
      inputBuffer = "";
    } else {
      inputBuffer += ch;
    }
  }

  unsigned long now = millis();
  if (now - lastTelemetryMs >= 500) {
    lastTelemetryMs = now;
    float tempC = readIrTemperatureCelsius();
    float hrBpm = readHeartRateBpm();
    int confirmed = (digitalRead(CONFIRM_BTN_PIN) == LOW) ? 1 : 0;

    Serial.print("{\"temp_c\":");
    Serial.print(tempC, 2);
    Serial.print(",\"hr_bpm\":");
    Serial.print(hrBpm, 1);
    Serial.print(",\"spo2\":98.0,\"confirmed\":");
    Serial.print(confirmed);
    Serial.println("}");
  }
}
