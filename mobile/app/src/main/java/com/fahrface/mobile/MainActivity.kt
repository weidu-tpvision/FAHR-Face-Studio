package com.fahrface.mobile

import androidx.compose.ui.graphics.asAndroidBitmap
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock

import android.Manifest
import android.content.pm.PackageManager
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.result.contract.ActivityResultContracts
import androidx.activity.SystemBarStyle
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.Image
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.activity.compose.BackHandler
import androidx.activity.enableEdgeToEdge
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import kotlinx.coroutines.launch
import kotlinx.coroutines.CancellationException
import kotlin.math.roundToInt
import kotlin.random.Random

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        val bars = SystemBarStyle.dark(android.graphics.Color.TRANSPARENT)
        enableEdgeToEdge(statusBarStyle = bars, navigationBarStyle = bars)
        setContent {
            MaterialTheme(
                colorScheme = darkColorScheme(
                    background = BgObsidian,
                    surface = SurfaceSlate,
                    primary = SkyAccent,
                    secondary = SkyAccent, secondaryContainer = Color(0xFF143144),
                    onSecondaryContainer = SkyAccent, onPrimary = BgObsidian,
                    onBackground = TextPrimary, onSurface = TextPrimary, outline = BorderSubtle,
                    surfaceVariant = CardSlate, onSurfaceVariant = TextSecondary
                )
            ) {
                Surface(
                    modifier = Modifier.fillMaxSize(),
                    color = BgObsidian
                ) {
                    FAHRFaceMobileApp()
                }
            }
        }
    }
}

@Composable
fun FAHRFaceMobileApp() {
    val context = LocalContext.current
    val scope = rememberCoroutineScope()
    // Both models share the engine's aligned face cache.
    val inference = remember { Mutex() }

    var expanded by remember { mutableStateOf(false) }
    var settings by remember { mutableStateOf(false) }
    var selectedTab by remember { mutableIntStateOf(0) }
    var isLoading by remember { mutableStateOf(false) }
    var statusText by remember { mutableStateOf<String?>(null) }
    var errorMessage by remember { mutableStateOf<String?>(null) }

    var analysisResult by remember { mutableStateOf<AnalyzeResult?>(null) }
    var selectedFaceIdx by remember { mutableIntStateOf(0) }
    val faceAges = remember { mutableStateMapOf<Int, String>() }
    var sampleSelected by remember { mutableStateOf(false) }
    var requestId by remember { mutableIntStateOf(0) }
    var showLandmarks by remember { mutableStateOf(true) }
    var selectedDetector by remember { mutableStateOf("retinaface") }
    var lastAnalyzedBytes by remember { mutableStateOf<ByteArray?>(null) }

    // Tab 2 state
    var heatmapOpacity by remember { mutableFloatStateOf(0.55f) }
    var showPatchGrid by remember { mutableStateOf(true) }

    // Tab 3 state
    var maeResult by remember { mutableStateOf<MaeResult?>(null) }
    var isMaeLoading by remember { mutableStateOf(false) }

    val activeFace = analysisResult?.faces?.getOrNull(selectedFaceIdx)
    var mesh by remember(analysisResult, activeFace) { mutableStateOf<GnmMesh?>(null) }
    var sides by remember(analysisResult, activeFace) { mutableStateOf(SidePhotos()) }

    fun triggerAnalysis(bytes: ByteArray, detector: String = selectedDetector, sample: Boolean = false) {
        val request = ++requestId
        sampleSelected = sample
        lastAnalyzedBytes = bytes
        analysisResult = null
        maeResult = null
        faceAges.clear()
        isMaeLoading = false
        scope.launch {
            isLoading = true
            errorMessage = null
            statusText = "Analyzing portrait on device…"
            try {
                val res = inference.withLock {
                    if (request != requestId) return@launch
                    OnDeviceAiEngine.analyzePhotoOnDevice(context, bytes, detectorBackend = detector)
                }
                if (request != requestId) return@launch
                analysisResult = res
                selectedFaceIdx = 0
                if (sample) faceAges[0] = "42"
                if (res.faces.isNotEmpty()) {
                    val result = inference.withLock { OnDeviceAiEngine.runMaeOnDevice(context, 0, 42) }
                    if (request == requestId && selectedFaceIdx == 0) maeResult = result
                }
            } catch (e: Exception) {
                if (request == requestId) errorMessage = e.message ?: "Analysis failed."
            } finally {
                if (request == requestId) {
                    isLoading = false
                    statusText = null
                }
            }
        }
    }

    fun triggerMae(seed: Int = Random.nextInt(100000)) {
        val face = analysisResult?.faces?.getOrNull(selectedFaceIdx) ?: return
        val request = requestId
        maeResult = null
        scope.launch {
            isMaeLoading = true
            try {
                val result = inference.withLock {
                    if (request != requestId || selectedFaceIdx != face.faceId) return@launch
                    OnDeviceAiEngine.runMaeOnDevice(context, face.faceId, seed)
                }
                if (request == requestId && selectedFaceIdx == face.faceId) maeResult = result
            } catch (e: Exception) {
                if (request == requestId && selectedFaceIdx == face.faceId) errorMessage = "MAE error: ${e.message}"
            } finally {
                if (request == requestId && selectedFaceIdx == face.faceId) isMaeLoading = false
            }
        }
    }

    // Automatically run the bundled sample portrait on first launch
    LaunchedEffect(Unit) {
        try {
            val sampleBytes = OnDeviceAiEngine.loadBundledSampleBytes(context)
            triggerAnalysis(sampleBytes, sample = true)
        } catch (e: Exception) {
            errorMessage = e.message ?: "Could not load sample."
        }
    }

    val cameraLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.TakePicturePreview()
    ) { bmp ->
        if (bmp != null) {
            triggerAnalysis(OnDeviceAiEngine.bitmapToJpegBytes(bmp))
        }
    }

    val galleryLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.GetContent()
    ) { uri ->
        if (uri != null) {
            val bytes = context.contentResolver.openInputStream(uri)?.use { it.readBytes() }
            if (bytes != null) {
                triggerAnalysis(bytes)
            }
        }
    }

    // Declaring CAMERA for live mode also requires a grant before ACTION_IMAGE_CAPTURE.
    val takeSelfie = rememberCameraAction(
        granted = { cameraLauncher.launch(null) },
        denied = { errorMessage = "Camera permission is needed for selfies. You can still use the gallery." }
    )

    BackHandler(enabled = expanded) { expanded = false }
    if (settings) DetectorSettings(selectedDetector, dismiss = { settings = false }) { detector ->
        settings = false
        if (detector != selectedDetector) {
            selectedDetector = detector
            lastAnalyzedBytes?.let { triggerAnalysis(it, detector, sampleSelected) }
        }
    }

    Scaffold(
        topBar = {
            if (!expanded) StudioHeader(sample = {
                scope.launch {
                    try {
                        triggerAnalysis(OnDeviceAiEngine.loadBundledSampleBytes(context), sample = true)
                    } catch (e: Exception) {
                        errorMessage = e.message ?: "Could not load sample."
                    }
                }
            }, settings = { settings = true })
        },
        bottomBar = {
            if (!expanded) StudioNavigation(selectedTab) { selectedTab = it }
        }
    ) { padding ->
        key(selectedTab) {
            val scroll = rememberScrollState()
            LaunchedEffect(expanded, analysisResult) { scroll.scrollTo(0) }
            Column(
                Modifier.fillMaxSize().padding(padding).consumeWindowInsets(padding)
                    .imePadding().verticalScroll(scroll).padding(horizontal = if (expanded) 4.dp else 16.dp),
                horizontalAlignment = Alignment.CenterHorizontally
            ) {
                Column(Modifier.widthIn(max = 590.dp).fillMaxWidth(), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                    if (isLoading) {
                        LinearProgressIndicator(Modifier.fillMaxWidth())
                        statusText?.let { Hint(it) }
                    }
                    errorMessage?.let { message ->
                        Row(verticalAlignment = Alignment.CenterVertically) {
                            Text(message, Modifier.weight(1f), color = AmberWarn)
                            TextButton(onClick = { errorMessage = null }) { Text("Dismiss") }
                        }
                    }
                    val faces = analysisResult?.faces.orEmpty()
                    if (faces.size > 1) {
                        Row(Modifier.horizontalScroll(rememberScrollState()), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                            faces.forEachIndexed { index, face ->
                                FilterChip(selected = selectedFaceIdx == index, onClick = {
                                    if (selectedFaceIdx != index) {
                                        selectedFaceIdx = index
                                        triggerMae(42)
                                    }
                                }, label = { Text("Face ${index + 1} · %.1f".format(face.predictedAge)) })
                            }
                        }
                    }
                    val toggle = { expanded = !expanded }
                    when (selectedTab) {
                        0 -> AnalyzeStudio(analysisResult, selectedFaceIdx, showLandmarks, { showLandmarks = it },
                            faceAges[selectedFaceIdx].orEmpty(), { value ->
                                if (value.isEmpty() || (value.length <= 3 && value.toIntOrNull() in 1..120)) {
                                    faceAges[selectedFaceIdx] = value
                                }
                            }, takeSelfie, { galleryLauncher.launch("image/*") }, expanded, toggle)
                        1 -> ExplainStudio(activeFace, heatmapOpacity, { heatmapOpacity = it },
                            showPatchGrid, { showPatchGrid = it }, expanded, toggle)
                        2 -> ReconstructStudio(maeResult, isMaeLoading || isLoading, activeFace != null,
                            { triggerMae() }, expanded, toggle)
                        3 -> if (!isLoading) {
                            FaceMeshTab(analysisResult, selectedFaceIdx, mesh,
                                sides = sides, setSides = { sides = it },
                                onMesh = { mesh = it }, onScan = { selectedTab = 0 },
                                expanded = expanded, toggle = toggle)
                        }
                    }
                    Spacer(Modifier.height(6.dp))
                }
            }
        }
    }
}

@Composable
internal fun rememberCameraAction(granted: () -> Unit, denied: () -> Unit): () -> Unit {
    val context = LocalContext.current
    val request = rememberLauncherForActivityResult(ActivityResultContracts.RequestPermission()) { allowed ->
        if (allowed) granted() else denied()
    }
    return {
        if (context.checkSelfPermission(Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) {
            granted()
        } else {
            request.launch(Manifest.permission.CAMERA)
        }
    }
}

@Composable
private fun FaceMeshTab(
    result: AnalyzeResult?, index: Int, mesh: GnmMesh?,
    sides: SidePhotos, setSides: (SidePhotos) -> Unit,
    onMesh: (GnmMesh) -> Unit, onScan: () -> Unit,
    expanded: Boolean, toggle: () -> Unit
) {
    val context = LocalContext.current.applicationContext
    val face = result?.faces?.getOrNull(index)
    val image = result?.originalBitmap
    var opacity by remember { mutableFloatStateOf(0.9f) }
    var failure by remember(face) { mutableStateOf<String?>(null) }
    var attempt by remember(face) { mutableIntStateOf(0) }
    var live by remember { mutableStateOf(false) }
    var animating by remember(mesh, face) { mutableStateOf(false) }
    var showHead by remember(mesh) { mutableStateOf(false) }
    var photosOpen by remember(mesh) { mutableStateOf(false) }
    var quality by remember { mutableStateOf(HeadQuality.FAST) }
    var head by remember(mesh, sides, quality) { mutableStateOf<FittedHead?>(null) }
    var fitError by remember(mesh, sides, quality) { mutableStateOf<String?>(null) }
    var denied by remember { mutableStateOf(false) }
    val startCamera = rememberCameraAction(
        granted = { denied = false; if (showHead) animating = true else live = true },
        denied = { denied = true }
    )
    StudioTitle(if (showHead) "3D head" else "Face mesh") {
        Text(if (showHead) "GNM Head v4" else "GNM Edge XXS", color = TextSecondary, fontSize = 13.sp)
        ExpandButton(expanded, toggle)
    }
    Button(
        onClick = {
            if (animating) animating = false else if (live) live = false else startCamera()
        },
        enabled = !showHead || head != null,
        modifier = Modifier.fillMaxWidth().heightIn(min = 48.dp),
        shape = RoundedCornerShape(14.dp),
        colors = ButtonDefaults.buttonColors(
            containerColor = if (live || animating) Color(0xFFBE123C) else SkyAccent,
            contentColor = if (live || animating) Color.White else BgObsidian
        )
    ) {
        Text(when {
            animating -> "Stop live animation"
            showHead -> "Start live animation"
            live -> "Stop live tracking"
            else -> "Start live tracking"
        })
    }
    if (denied) {
        Text("Allow Camera in app settings for live tracking. Photo analysis is still available.", color = AmberWarn)
    }
    if (live) {
        LiveMeshCamera(opacity, onStop = { live = false })
        MeshOpacity(opacity) { opacity = it }
        return
    }
    if (image == null || face == null) {
        Text("Scan a portrait or tap Sample to map 729 facial landmarks offline.", color = TextSecondary)
        Button(onClick = onScan) { Text("Go to Analyze") }
        return
    }
    if (face.landmarks == null) {
        Text("No face detected. Using the full image as a pre-cropped portrait.", color = AmberWarn)
    }
    if (mesh == null) {
        LaunchedEffect(image, face, attempt) {
            failure = null
            try {
                onMesh(GnmLandmarks.predict(context, image, face.bbox))
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                failure = e.message ?: "Could not run the bundled face mesh."
            } catch (e: LinkageError) {
                failure = "LiteRT is unavailable on this device."
            }
        }
        if (failure != null) {
            Text("Face mesh unavailable. $failure", color = AmberWarn)
            OutlinedButton(onClick = { attempt++ }) { Text("Retry") }
        } else {
            LinearProgressIndicator(Modifier.fillMaxWidth())
            Text("Mapping 729 points on device…", color = TextSecondary)
        }
        return
    }
    Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(10.dp)) {
        FilterChip(modifier = Modifier.weight(1f), selected = !showHead, onClick = { animating = false; showHead = false },
            label = { Text("729 points") })
        FilterChip(modifier = Modifier.weight(1f), selected = showHead, onClick = { showHead = true },
            label = { Text("3D Head") })
        if (showHead && !animating) {
            AssistChip(onClick = { photosOpen = true }, label = { Text("Photos · ${1+sides.views.size}") })
        }
    }
    if (showHead) {
        if (!animating) {
            Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                for (preset in HeadQuality.entries) {
                    FilterChip(modifier = Modifier.weight(1f), selected = quality == preset,
                        onClick = { quality = preset }, label = { Text(preset.label) })
                }
            }
        }
        if (photosOpen) HeadPhotos(mesh.crop, sides, { photosOpen = false }) {
            setSides(it)
            photosOpen = false
        }
        val photos = remember(mesh, sides, image) {
            listOf(PhotoView(mesh.points, mesh.cropToImage, image.asAndroidBitmap())) + sides.views
        }
        val fitted = head
        if (fitted != null) {
            var samples by remember(fitted, face) { mutableStateOf<IntArray?>(null) }
            LaunchedEffect(fitted, face) {
                val map = face.heatmapBitmap ?: return@LaunchedEffect
                samples = withContext(Dispatchers.Default) {
                    fitted.projection.sample(fitted.triangles, mesh.cropToImage, face.imageToCrop,
                        image.width, image.height, map.asAndroidBitmap())
                }
            }
            val texture by produceState<HeadTexture?>(null, fitted, image) {
                value = withContext(Dispatchers.Default) {
                    fitted.atlas.bake(fitted, photos)
                }
            }
            HeadViewer(fitted, animating, samples, texture, expanded) { animating = false }
        } else {
            LaunchedEffect(photos, quality) {
                fitError = null
                try {
                    head = HeadReconstruction.fitViews(context, photos.map { it.points }, quality)
                } catch (e: CancellationException) {
                    throw e
                } catch (e: Exception) {
                    fitError = e.message ?: "Could not fit the 3D head."
                }
            }
            if (fitError == null) {
                LinearProgressIndicator(Modifier.fillMaxWidth())
                Text(if (photos.size == 1) "Fitting GNM Head to 729 landmarks…"
                    else "Fitting one head to ${photos.size} photos…", color = TextSecondary)
            } else {
                Text("3D head unavailable. $fitError", color = AmberWarn)
                if (sides.views.isNotEmpty()) TextButton(onClick = { setSides(SidePhotos()) }) {
                    Text("Use front only")
                }
            }
        }
        return
    }
    Box(Modifier.fillMaxWidth().aspectRatio(1f).clip(RoundedCornerShape(18.dp))) {
        Image(mesh.crop, "Face ${index + 1} with 729 predicted landmarks", Modifier.fillMaxSize())
        Canvas(Modifier.matchParentSize()) {
            val scale = size.width / GnmLandmarks.SIZE
            val radius = size.width * 0.0037f
            for (i in mesh.points.indices step 2) {
                val center = Offset((mesh.points[i] + 0.5f) * scale, (mesh.points[i + 1] + 0.5f) * scale)
                drawCircle(Color(0xFF082F49).copy(alpha = opacity), radius * 1.35f, center)
                drawCircle(Color(0xFF67E8F9).copy(alpha = opacity), radius, center)
            }
        }
    }
    Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
        Text("729 landmarks", color = SkyAccent, fontWeight = FontWeight.SemiBold)
        Text("${mesh.elapsedMs} ms  ·  Offline", color = EmeraldGood, fontSize = 13.sp)
    }
    MeshOpacity(opacity) { opacity = it }
}

@Composable
private fun MeshOpacity(opacity: Float, onChange: (Float) -> Unit) {
    Card(colors = CardDefaults.cardColors(containerColor = SurfaceSlate)) {
        Column(Modifier.padding(horizontal = 16.dp, vertical = 10.dp)) {
            Text("Point opacity   ${(opacity * 100).roundToInt()}%")
            Slider(value = opacity, onValueChange = onChange)
            Text("Slide to zero to hide the landmarks.", fontSize = 12.sp, color = TextSecondary)
        }
    }
}
