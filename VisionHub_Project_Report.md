# VisionHub: An Interactive Machine Learning Web Platform

**Major Project Report**
**Submitted in partial fulfillment of the requirement for the award of the degree of**
**Bachelor of Computer Applications (BCA)**

---

## 1. TITLE PAGE
**Project Title:** VisionHub - AI-Powered Gesture Control & Interaction System
**College:** Chandigarh College of Technology (CCT) Landran, Punjab
**University:** I.K. Gujral Punjab Technical University Kapurthala
**Batch:** 2023-2026

**Submitted By:** [Your Name]
**Roll No:** [Your Roll No]
**Supervisor:** [Supervisor Name]

---

## 2. CERTIFICATE BY GUIDE
This is to certify that the project entitled **"VisionHub"** is a bonafide work carried out by **[Your Name]** under my supervision and guidance. The project is being submitted as a part of the BCA 6th Semester curriculum. 

To the best of my knowledge, the work presented in this report is original and has not been submitted elsewhere for any other degree or diploma.

**Date:** ____________
**Place:** ____________

---

## 3. STUDENT DECLARATION
I, [Your Name] (Reg. No. [Your Reg No]), hereby declare that the Major Project titled **"VisionHub"** submitted in partial fulfillment of the requirements for the award of the degree of Bachelor of Computer Applications (BCA) is the result of my own independent work.

This project has been entirely developed by me during the 6th semester, and has not been submitted elsewhere for any academic or professional purpose. No part of this project has been copied from any source without proper acknowledgment, and it is original and genuine to the best of my knowledge.

**Signature:** ____________________
**Name:** [Your Name]
**Roll No:** [Your Roll No]

---

## 4. ABSTRACT
**VisionHub** is a cutting-edge interactive machine learning platform designed to facilitate touchless human-computer interaction (HCI). In an era where contactless technology is paramount, VisionHub provides a suite of tools that interpret human gestures into actionable computer commands. 

The project utilizes state-of-the-art Computer Vision libraries including **OpenCV** and **MediaPipe** to track 21 distinct hand landmarks in real-time. The core of the system is built on a **Micro-Service Architecture** where a Python-based AI engine communicates with a modern React.js frontend via high-speed WebSockets (Socket.io).

Key modules include a **Virtual Painter** for creative expression, a **Virtual Mouse** for OS-level control, and a **Gesture Reader** for American Sign Language recognition. The study concludes that by optimizing frame resolution and utilizing asynchronous threading, real-time AI processing can be efficiently achieved on consumer-grade hardware.

---

## 5. ACKNOWLEDGEMENT
It is our pleasure to be indebted to various people who directly or indirectly contributed to the development of this work. We express our sincere gratitude to **Dr. Davinder Singh**, worthy HOD and Training & Placement Incharge, for providing me the opportunity to undergo this project.

I would like to express my deepest appreciation to my supervisor, **[Supervisor Name]**, for their expert guidance, encouragement, and insightful feedback throughout the lifecycle of this project. Their mentorship was instrumental in navigating the complexities of Deep Learning and real-time streaming.

Lastly, I would like to thank my family and friends for their unwavering support and patience. This achievement would not have been possible without their constant motivation.

---

## 6. TABLE OF CONTENTS
1.  **Chapter 1: Introduction**
    *   1.1 Overview
    *   1.2 Motivation
    *   1.3 Problem Statement
2.  **Chapter 2: Need, Scope and Objectives**
    *   2.1 Need of the Study
    *   2.2 Scope of the Project
    *   2.3 Objectives
3.  **Chapter 3: Research Methodology**
    *   3.1 Literature Review
    *   3.2 Feasibility Study
    *   3.3 Technology Stack
    *   3.4 Software Requirement Specification (SRS)
4.  **Chapter 4: System Design and Data Analysis**
    *   4.1 System Architecture
    *   4.2 Data Flow Diagrams (DFD)
    *   4.3 Algorithm Design (MediaPipe Hand Tracking)
5.  **Chapter 5: Implementation and Modules**
    *   5.1 Module 1: Virtual Painter
    *   5.2 Module 2: Virtual Mouse
    *   5.3 Module 3: Gesture Reader (ASL)
6.  **Chapter 6: Testing and Performance Optimization**
    *   6.1 Unit & Integration Testing
    *   6.2 Lag Reduction & Optimization Techniques
7.  **Chapter 7: Conclusion and Future Scope**
    *   7.1 Conclusion
    *   7.2 Limitations
    *   7.3 Future Enhancements
8.  **References and Bibliography**

---

## CHAPTER 1: INTRODUCTION
### 1.1 Overview
In recent years, Human-Computer Interaction (HCI) has evolved from command-line interfaces to Graphical User Interfaces (GUI), and now towards Natural User Interfaces (NUI). **VisionHub** is an implementation of NUI that uses Computer Vision to treat hand gestures as input data.

### 1.2 Motivation
The primary motivation behind VisionHub is to eliminate the need for physical input devices in scenarios where they are impractical, such as in sterile medical environments, during presentations, or for users with physical disabilities.

### 1.3 Problem Statement
Most current AI projects in hand tracking are built as standalone desktop applications using `cv2.imshow()`, which limits their accessibility. There is a significant technical gap in bringing these high-performance AI models to a polished, web-based dashboard that can be accessed via a standard browser.

---

## CHAPTER 2: NEED, SCOPE AND OBJECTIVES
### 2.1 Need of the Study
The need for this study arises from the increasing reliance on touchless technology. As AI models become more efficient, it is critical to understand how to integrate them into modern web ecosystems without sacrificing performance.

### 2.2 Scope of the Project
The scope includes:
*   Real-time processing of video frames at 15-20 FPS.
*   Accurate detection of 21 hand landmarks.
*   Cross-platform compatibility (Windows/Linux/Mac).
*   Interactive UI for module switching.

### 2.3 Objectives
1.  To develop a robust **HandDetector** class using MediaPipe.
2.  To create a **Virtual Painter** with color selection and smoothing.
3.  To implement a **Virtual Mouse** with left-click and cursor movement functionality.
4.  To train/integrate a **CNN Model** for ASL recognition.

---

## CHAPTER 3: RESEARCH METHODOLOGY
### 3.1 Feasibility Study
*   **Technical Feasibility:** The project uses Python 3.11 and React 18, both of which are mature technologies capable of handling the required load.
*   **Operational Feasibility:** The system requires only a standard webcam and a modern browser, making it highly feasible for everyday use.
*   **Economic Feasibility:** The project is built entirely on Open Source software, requiring zero licensing costs.

### 3.2 Technology Stack (Deep Dive)
*   **Frontend (UI/UX):** Developed using React.js with Vite for fast HMR. We utilized **Framer Motion** for micro-animations and **Lucide Icons** for a premium aesthetic.
*   **Backend (AI Engine):** Built on Flask. We utilized **Flask-SocketIO** for bi-directional communication.
*   **AI Libraries:** 
    *   **MediaPipe:** Used for the skeleton-based hand tracking.
    *   **OpenCV:** Used for image manipulation (flipping, drawing, color conversion).
    *   **TensorFlow:** Used for the gesture classification model.

### 3.3 Software Requirement Specification (SRS)
*   **Functional Requirements:**
    1.  The system must capture frames from the client webcam.
    2.  The backend must return processed frames with overlaid landmarks.
    3.  The system must identify specific gestures for "Click" and "Draw."
*   **Non-Functional Requirements:**
    1.  **Latency:** The round-trip time for a frame should be under 150ms.
    2.  **Scalability:** The architecture should allow for more modules to be added easily.

---

## CHAPTER 4: SYSTEM DESIGN AND DATA ANALYSIS
### 4.1 System Architecture
VisionHub follows a **Client-Server Architecture** using WebSockets. 
1.  **Client (React):** Captures a screenshot from the `<Webcam>` component.
2.  **Transport:** Sends the Base64 image string via `socket.emit('frame')`.
3.  **Server (Flask):** Decodes the image, runs it through the `HandDetector`, and applies module-specific logic.
4.  **Response:** Encodes the result as a JPEG and emits it back to the client.

### 4.2 Algorithm Design
The **MediaPipe Hand Landmarker** model uses a single-shot detector for hand palm detection and then performs precise keypoint localization of 21 3D hand-knuckle coordinates inside the detected hand regions.

---

## CHAPTER 5: IMPLEMENTATION AND MODULES
### 5.1 Virtual Painter
The painter module tracks the position of the index finger. If the "Selection Mode" (index and middle fingers up) is detected, the user can change colors. If only the index finger is up, the "Drawing Mode" is active, and a line is drawn on the canvas.

### 5.2 Virtual Mouse
The mouse module uses the coordinate space of the camera and maps it to the screen resolution. 
*   **Movement:** Tracked using the index finger tip.
*   **Clicking:** Triggered when the distance between the index and middle finger tips falls below a certain threshold (e.g., 40 pixels).

### 5.3 Gesture Reader
This module crops the hand region from the image, resizes it to 300x300 pixels, and passes it to a pre-trained Keras model. The model predicts one of 25 labels corresponding to the hand gesture.

---

## CHAPTER 6: TESTING AND OPTIMIZATION
### 6.1 Testing Methodology
*   **Unit Testing:** Each Python module was tested using static images to verify landmark accuracy.
*   **Performance Testing:** We measured the "Time per Frame" (TPF). Initially, it was 250ms, which was unacceptable.
### 6.2 Optimization Techniques Applied
1.  **Resolution Reduction:** Lowered capture resolution to 640x360.
2.  **JPEG Compression:** Set quality to 40% to reduce network payload.
3.  **Threading Mode:** Switched Socket.IO to threading mode to prevent Windows socket blocking.
4.  **Frame Throttling:** Implemented a "Lock" mechanism on the frontend to prevent sending new frames until the previous one is processed.

---

## CHAPTER 7: CONCLUSION AND FUTURE SCOPE
### 7.1 Conclusion
VisionHub successfully achieves its goal of providing a web-based gesture interface. The integration of React and Flask provides a scalable foundation for future AI web applications.

### 7.2 Future Enhancements
*   Adding voice-command integration alongside gestures.
*   Improving the ASL model to support full sentence construction.
*   Implementing multi-user support for collaborative virtual painting.

---

## REFERENCES AND BIBLIOGRAPHY
1.  Zhang, F., et al. (2020). "MediaPipe Hands: On-device Real-time Hand Tracking."
2.  Flask-SocketIO Documentation: https://flask-socketio.readthedocs.io/
3.  React Documentation: https://react.dev/
4.  TensorFlow Keras API: https://www.tensorflow.org/guide/keras
