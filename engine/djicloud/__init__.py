"""DJI Cloud API link for drones flown with DJI Pilot 2 (Mavic 3 Enterprise, Matrice 4E/4T, M30, M350...).

What it gives (DJI Cloud API, "Pilot to cloud", github.com/dji-sdk/Cloud-API-Doc):
  sign-in      DJI Pilot 2 > Cloud Service > Open Platform opens SOLGUARD's page (pilot.html); the pilot signs in with
               their SOLGUARD account and the page hands Pilot 2 the message server, the API address and the token
  missions     approved SOLGUARD missions appear in Pilot 2's route library ("wayline" HTTPS API): no download
  photos       Pilot 2 uploads the flight photos to SOLGUARD's photo store (S3 / MinIO, short-lived credentials)
               and reports each one; they arrive in Photo quality: no upload by hand
  live status  the controller and the drone report position, battery, GPS and flight state over MQTT
Not possible with a controller-flown drone: starting, pausing or stopping the flight from the web. The pilot flies
the mission in Pilot 2; remote start exists only for drones in a DJI Dock.

Parts that run next to the engine (make djicloud): Mosquitto (MQTT message server) and MinIO (photo store).
"""
