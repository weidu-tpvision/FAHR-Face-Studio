plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
    id("org.jetbrains.kotlin.plugin.compose")
}

android {
    namespace = "com.fahrface.mobile"
    compileSdk = 36

    defaultConfig {
        applicationId = "com.fahrface.mobile"
        minSdk = 26
        targetSdk = 36
        versionCode = 1
        versionName = "1.0.0"
        testInstrumentationRunner = "androidx.test.runner.AndroidJUnitRunner"
    }

    buildTypes {
        release {
            isMinifyEnabled = false
        }
    }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    kotlinOptions {
        jvmTarget = "17"
    }
    buildFeatures {
        compose = true
    }
    androidResources {
        noCompress += listOf("onnx", "tflite", "bin")
    }
}

val verifyGnmAsset by tasks.registering {
    val model = layout.projectDirectory.file("src/main/assets/gnm_edge_xxs.tflite")
    val head = layout.projectDirectory.file("src/main/assets/gnm_head_v4.bin")
    doLast {
        check(model.asFile.length() == 33_359_088L) {
            "Missing or incomplete Edge XXS model. Run python setup_gnm_android.py from the repository root."
        }
        check(head.asFile.length() == 11_045_095L) {
            "Missing GNM Head basis. Run python setup_gnm_android.py from the repository root."
        }
    }
}
tasks.named("preBuild") { dependsOn(verifyGnmAsset) }

dependencies {
    androidTestImplementation("androidx.test:runner:1.7.0")
    androidTestImplementation("androidx.test.ext:junit:1.3.0")
    // Older Espresso injection code calls InputManager.getInstance, removed on API 37.
    androidTestImplementation("androidx.test.espresso:espresso-core:3.8.0-alpha04")
    val composeBom = platform("androidx.compose:compose-bom:2024.10.01")
    androidTestImplementation(composeBom)
    androidTestImplementation("androidx.compose.ui:ui-test-junit4")
    implementation(composeBom)
    implementation("androidx.core:core-ktx:1.15.0")
    implementation("androidx.lifecycle:lifecycle-runtime-ktx:2.8.7")
    implementation("androidx.activity:activity-compose:1.9.3")
    val cameraX = "1.4.2"
    implementation("androidx.camera:camera-camera2:$cameraX")
    implementation("androidx.camera:camera-lifecycle:$cameraX")
    implementation("androidx.camera:camera-view:$cameraX")
    implementation("androidx.lifecycle:lifecycle-runtime-compose:2.8.7")
    implementation("androidx.compose.ui:ui")
    implementation("androidx.compose.ui:ui-graphics")
    implementation("androidx.compose.material3:material3")
    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-android:1.9.0")
    // The 1.20 JNI bridge was aligned to 4 KB and triggered compatibility mode on 16 KB devices.
    implementation("com.microsoft.onnxruntime:onnxruntime-android:1.23.2")
    implementation("com.google.ai.edge.litert:litert:1.4.1")
    implementation("androidx.exifinterface:exifinterface:1.3.7")
}
