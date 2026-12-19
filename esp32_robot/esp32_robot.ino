// ESP32 4WD robot - UDP motor receiver (ESP32 Arduino Core 3.x)
//
// Commands (UDP port 4210, or typed in the Serial Monitor at 115200):
//   D,<left>,<right>   signed wheel speeds -255..255 (main command used by the host app)
//   S                  stop
//   P                  ping -> replies "PONG,<failsafe 0/1>,<rssi>,<uptime_s>"
//   F[,spd] L[,spd] R[,spd]   legacy: forward / spin left / spin right
//   V,<spd>            legacy: set default forward speed
//
// SAFETY: if no motion command arrives for FAILSAFE_MS, the motors stop by themselves
// (host crashed, Wi-Fi dropped, camera stalled...). The host sends a command ~20x per second.

#include <WiFi.h>
#include <WiFiUdp.h>

// ---------------- Wi-Fi ----------------
const char* WIFI_SSID = "MALANON WIFI 2.4G";  // 2.4 GHz network shared with the PC and phone
const char* WIFI_PASS = "Malanon@dmin2027";

// Optional fixed IP so the host never needs a new address after a router restart.
// Set USE_STATIC_IP true and make sure the address is outside the router's DHCP range.
#define USE_STATIC_IP true
IPAddress STATIC_IP(192, 168, 1, 7);
IPAddress GATEWAY(192, 168, 1, 1);
IPAddress SUBNET(255, 255, 255, 0);
IPAddress DNS_SRV(8, 8, 8, 8);

const unsigned int LOCAL_PORT = 4210;

// ---------------- Pins (HW-095 / L298N) ----------------
const int IN1 = 26;  // Left motors
const int IN2 = 27;
const int IN3 = 14;  // Right motors
const int IN4 = 13;  // moved from GPIO12 (strapping pin - can block booting)
const int ENA = 25;  // Left speed  (remove the ENA/ENB jumper caps!)
const int ENB = 33;  // Right speed

// ---------------- Tuning ----------------
const int  PWM_FREQ = 1000;
const int  PWM_RES = 8;                      // 0..255
const int  MIN_PWM = 90;                     // L298N + motors stall below this; raise if wheels hum without moving
const unsigned long FAILSAFE_MS = 400;
const bool INVERT_LEFT = false;              // flip if a side drives backwards
const bool INVERT_RIGHT = false;
const bool DEBUG_PRINT = false;              // print every command (slows the loop slightly)

int baseSpeed = 180;
int turnSpeed = 170;

WiFiUDP udp;
char packetBuffer[64];
unsigned long lastCmdMs = 0;
unsigned long lastWifiCheck = 0;
bool failsafeActive = false;
bool wifiWasUp = false;
int curL = 0, curR = 0;

// ---------------- motor helpers ----------------
int pwmFromSpeed(int s) {
  if (s <= 0) return 0;
  if (s > 255) s = 255;
  return map(s, 1, 255, MIN_PWM, 255);       // skip the dead zone
}

void setMotor(int inA, int inB, int en, int v, bool invert) {
  if (invert) v = -v;
  if (v > 0)      { digitalWrite(inA, HIGH); digitalWrite(inB, LOW); }
  else if (v < 0) { digitalWrite(inA, LOW);  digitalWrite(inB, HIGH); }
  else            { digitalWrite(inA, LOW);  digitalWrite(inB, LOW); }
  ledcWrite(en, pwmFromSpeed(abs(v)));
}

void drive(int left, int right) {
  left = constrain(left, -255, 255);
  right = constrain(right, -255, 255);
  setMotor(IN1, IN2, ENA, left, INVERT_LEFT);
  setMotor(IN3, IN4, ENB, right, INVERT_RIGHT);
  curL = left;
  curR = right;
}

void stopMotors() { drive(0, 0); }

// ---------------- command handling ----------------
void handleCommand(char* msg) {
  for (char* p = msg; *p; ++p) *p = toupper(*p);
  while (*msg == ' ') msg++;
  char c = msg[0];

  if (c == 'P') {                            // ping: does NOT count as a motion command
    udp.beginPacket(udp.remoteIP(), udp.remotePort());
    udp.printf("PONG,%d,%d,%lu", failsafeActive ? 1 : 0, WiFi.RSSI(), millis() / 1000);
    udp.endPacket();
    return;
  }

  int arg = -1;
  char* comma = strchr(msg, ',');
  if (comma && c != 'D') arg = constrain(atoi(comma + 1), 0, 255);

  bool motion = true;
  if (c == 'D') {
    int l = 0, r = 0;
    if (sscanf(msg, "D,%d,%d", &l, &r) == 2) drive(l, r);
    else motion = false;
  } else if (c == 'S') {
    stopMotors();
  } else if (c == 'F') {
    int s = arg >= 0 ? arg : baseSpeed;  drive(s, s);
  } else if (c == 'L') {
    int s = arg >= 0 ? arg : turnSpeed;  drive(-s, s);
  } else if (c == 'R') {
    int s = arg >= 0 ? arg : turnSpeed;  drive(s, -s);
  } else if (c == 'V' && arg >= 0) {
    baseSpeed = arg;
    motion = false;
  } else {
    motion = false;
    Serial.print("Unknown command: ");
    Serial.println(msg);
  }

  if (motion) {
    lastCmdMs = millis();
    if (failsafeActive) { failsafeActive = false; Serial.println("Failsafe cleared"); }
    if (DEBUG_PRINT) { Serial.printf("L=%d R=%d\n", curL, curR); }
  }
}

// ---------------- Wi-Fi ----------------
void connectWifi() {
  stopMotors();
  WiFi.mode(WIFI_STA);
#if USE_STATIC_IP
  WiFi.config(STATIC_IP, GATEWAY, SUBNET, DNS_SRV);
#endif
  WiFi.setAutoReconnect(true);
  Serial.print("Connecting to Wi-Fi");
  while (WiFi.status() != WL_CONNECTED) {
    WiFi.begin(WIFI_SSID, WIFI_PASS);
    unsigned long t0 = millis();
    while (WiFi.status() != WL_CONNECTED && millis() - t0 < 15000) {
      delay(300);
      Serial.print(".");
    }
    if (WiFi.status() != WL_CONNECTED) {
      Serial.println("\nRetrying...");
      WiFi.disconnect();
      delay(500);
    }
  }
  WiFi.setSleep(false);                      // big latency win: no modem power-save
  Serial.println();
  Serial.print("Connected! ESP32 IP: ");
  Serial.println(WiFi.localIP());
  wifiWasUp = true;
}

void maintainWifi() {
  if (millis() - lastWifiCheck < 1000) return;
  lastWifiCheck = millis();
  bool up = (WiFi.status() == WL_CONNECTED);
  if (!up) {
    stopMotors();
    if (wifiWasUp) Serial.println("Wi-Fi lost - motors stopped, reconnecting...");
    wifiWasUp = false;
    WiFi.reconnect();
  } else if (!wifiWasUp) {
    wifiWasUp = true;
    WiFi.setSleep(false);
    udp.stop();
    udp.begin(LOCAL_PORT);
    Serial.print("Wi-Fi back, IP: ");
    Serial.println(WiFi.localIP());
  }
}

// ---------------- Arduino ----------------
void setup() {
  Serial.begin(115200);
  Serial.setTimeout(20);
  delay(200);

  pinMode(IN1, OUTPUT); pinMode(IN2, OUTPUT);
  pinMode(IN3, OUTPUT); pinMode(IN4, OUTPUT);
  ledcAttach(ENA, PWM_FREQ, PWM_RES);        // Core 3.x API
  ledcAttach(ENB, PWM_FREQ, PWM_RES);
  stopMotors();

  connectWifi();
  udp.begin(LOCAL_PORT);
  Serial.printf("Listening for UDP on port %u\n", LOCAL_PORT);
  Serial.println("Commands: D,left,right | S | P | F/L/R[,spd]");
  lastCmdMs = millis();
}

void loop() {
  maintainWifi();

  // 1. UDP packets (drain everything that is waiting)
  int packetSize = udp.parsePacket();
  while (packetSize > 0) {
    int len = udp.read(packetBuffer, sizeof(packetBuffer) - 1);
    if (len > 0) {
      packetBuffer[len] = '\0';
      handleCommand(packetBuffer);
    }
    packetSize = udp.parsePacket();
  }

  // 2. Serial Monitor fallback for bench testing
  if (Serial.available() > 0) {
    String s = Serial.readStringUntil('\n');
    s.trim();
    if (s.length() > 0 && s.length() < sizeof(packetBuffer)) {
      s.toCharArray(packetBuffer, sizeof(packetBuffer));
      handleCommand(packetBuffer);
    }
  }

  // 3. Failsafe: no fresh motion command -> stop
  if ((curL != 0 || curR != 0) && (millis() - lastCmdMs > FAILSAFE_MS)) {
    stopMotors();
    failsafeActive = true;
    Serial.println("FAILSAFE: no command received - motors stopped");
  }
}
