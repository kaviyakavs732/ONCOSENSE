package com.oncosense;

import org.springframework.boot.SpringApplication;
import org.springframework.boot.autoconfigure.SpringBootApplication;

/**
 * OncoSense Java Backend
 * ─────────────────────────────────────────────────────
 * Spring Boot gateway that:
 *  1. Accepts requests from the HTML/JS frontend (CORS-enabled)
 *  2. Forwards to the Python Flask ML API (localhost:5000)
 *  3. Returns structured JSON responses back to the browser
 *
 * Port: 8080  (configure in src/main/resources/application.properties)
 */
@SpringBootApplication
public class OncoSenseApplication {
    public static void main(String[] args) {
        SpringApplication.run(OncoSenseApplication.class, args);
    }
}
